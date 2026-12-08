from paths import DATA_ROOT, QWEN_MODEL, WORK_ROOT, YOLO_WEIGHTS
import argparse
import os

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="PEER-VAD video processing pipeline"
    )

    parser.add_argument("--benchmark", type=str, default="ar",
                        help="Dataset benchmark: ar / stgnf / ...")
    parser.add_argument("--dataset", type=str, default="shanghaitech",
                        help="Dataset : shanghaitech / ped2 / ...")
    parser.add_argument("--version", type=str, default="v1",
                        help="Version suffix, e.g., v1, v2, v3")

    parser.add_argument("--clean_mode", type=str, default="emr_new_2",
                        help="Cleaning mode: emr / emr_new / emr_new_2")

    parser.add_argument("--debug_emr", action="store_true",
                        help="Enable debugging for EMR (disable MMG)")


    parser.add_argument("--base_dir", type=str, 
                        default=f"{DATA_ROOT}",
                        help="Base dataset directory")

    parser.add_argument("--model_path", type=str,
                        default=f"{QWEN_MODEL}",
                        help="Qwen2-VL model path")

    parser.add_argument("--yolo_path", type=str,
                        default=f"{YOLO_WEIGHTS}",
                        help="YOLO model path")

    parser.add_argument("--speed_dict", type=str,
                        default=None,
                        help="Speed dictionary JSON path")

    parser.add_argument("--mem_version", type=str, default="1",
                        help="Version of memory")
    args = parser.parse_args(argv)
    args.base_dir = os.path.abspath(os.path.expanduser(args.base_dir))
    if args.speed_dict is None:
        filename = (
            "test_speed_error_Pred2.json" if args.dataset.lower() == "ped2"
            else "final_merged_speed_analysis_smoothed.json"
        )
        args.speed_dict = os.path.join(WORK_ROOT, filename)
    return args


# Parse command-line options before loading optional model dependencies.
# This also makes --help available without downloading or importing the models.
if __name__ == "__main__":
    args = parse_args()
    # Apply the CLI root before helper modules bind their shared path constants.
    import paths as _runtime_paths
    _runtime_paths.DATA_ROOT = args.base_dir
    DATA_ROOT = args.base_dir
    os.environ["PEER_VAD_DATA_ROOT"] = args.base_dir

import json
import os
import time
import torch
import pandas as pd
import numpy as np
import traceback
from datetime import datetime
from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration, AutoTokenizer

# === Import the refactored processing modules ===
# The core classes are implemented in the modules imported below.
from model.anomaly_detector import AnomalyDetector
from model.memory_manager import MemoryManager
from model.track_state import TrackState

from model.logic_flow import rollback_for_action, normalize_action
from logger import setup_logger


from utils import evaluate_vad_results, process_unknown
from emr import EMR
# Import the video evaluation helper from utils.
from utils import evaluate_video
from ultralytics import YOLO
# ==== Global configuration ====




def load_models():
    """Load the large models once for the entire run."""
    print("⏳ Loading Qwen2-VL Model...")
    processor = Qwen2VLProcessor.from_pretrained(CONFIG["model_path"], trust_remote_code=True, use_fast=False)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        CONFIG["model_path"],
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(CONFIG["model_path"], trust_remote_code=True)
    print("✅ Qwen2-VL Model Loaded.")
    print("⏳ Loading YOLO Model...")
    yolo_model = YOLO(CONFIG["yolo_path"]) # Load once
    yolo_model.to("cuda")
    print("✅ YOLO Loaded.")
    return model, processor, tokenizer, yolo_model

if __name__ == "__main__":
    CONFIG = {
        "benchmark": args.benchmark,
        "version_suffix": args.version,
        "clean_mode": args.clean_mode,
        "model_path": args.model_path,
        "yolo_path": args.yolo_path,
        "base_data_dir": f"{args.base_dir}/{args.dataset}",
        "speed_dict_path": args.speed_dict,
        "result_root": f"{args.base_dir}/{args.dataset}/selfmodify/result",
        "df_dict_root": f"{WORK_ROOT}/df_dict/df_dict_{args.dataset}",
    }
    print(CONFIG)
    debug_emr = args.debug_emr
    if debug_emr:
        resume = True
        mmg = False
    else:
        resume = False
        mmg = True

    # 1. Basic settings
    benchmark = CONFIG["benchmark"]
    VERSION = f'{benchmark}_{CONFIG["version_suffix"]}'
    MEM_VERSION = args.mem_version
    # 2. Load models outside the loop
    if not debug_emr:
        model, processor, tokenizer, yolo_model = load_models()
    else:
        model = processor =  tokenizer =  yolo_model = None

    
    # 3. Prepare the metrics CSV
    metrics_path = f"{CONFIG['result_root']}/auc_result/{benchmark}/overall_metrics_{VERSION}.csv"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    
    if os.path.exists(metrics_path):
        vid_df = pd.read_csv(metrics_path)
    else:
        vid_df = pd.DataFrame(columns=["vid_name", f"auc_base({benchmark})", "auc_OurModel(original)", "auc_OurModel(Processed)", "Improved", "Generated_time"])

    # 4. Load the video list
    vid_list_path = os.path.join(os.path.dirname(__file__), f"{args.dataset}_vidlist.npy")
    vid_list = np.load(vid_list_path, allow_pickle=False).tolist()
    
    
    # ==========================================
    # 🎬 Main video-processing loop
    # ==========================================
    for VID_NAME in vid_list:
        # Debug filter
        if VID_NAME not in ["01_0141"]: 
            # continue
            pass
        # Skip videos that have already been processed
        if VID_NAME in vid_df['vid_name'].tolist():
            print(f"⏭️ {VID_NAME} existed, skipping.")
            continue 

        try:
            # --- A. Initialize the processing environment ---
            logger, log_file = setup_logger(VID_NAME, args.dataset, VERSION, benchmark)
            logger.info(f"🚀 Start processing video {VID_NAME}")
            start_time = time.time()

            # Define paths
            CROP_DIR = f"{CONFIG['base_data_dir']}/selfmodify/crop/{args.dataset}/{VID_NAME}"
            INPUT_FOLDER = f"{CONFIG['base_data_dir']}/testing/frames/{VID_NAME}"
            BENCHMARK_MEM_PATH = f"{WORK_ROOT}/benchmark_memory/{args.dataset}/{benchmark}_mem_{MEM_VERSION}/{benchmark}_res_{VID_NAME}.json"
            logger.info(f"Using Memory:{BENCHMARK_MEM_PATH}")
            # Invocation and timing statistics
            STATS = {
                "INVOKE_DINO": 0, "DINO_TIME": 0.0,
                "INVOKE_LLM": 0, "LLM_TIME": 0.0
            }

            # --- B. Create the core processing objects ---
            # 1. Detector (visual analysis)
            detector = AnomalyDetector(
                vid_name=VID_NAME,
                model=model,
                yolo_model=yolo_model,
                tokenizer=tokenizer,
                processor=processor,
                stats=STATS,
                speed_dict_path=CONFIG["speed_dict_path"], 
            )
            
            
            # 3. Memory manager (event storage)
            memory_manager = MemoryManager(
                vid_name=VID_NAME,
                benchmark=benchmark,
                version=VERSION,
                result_root=f"{CONFIG['result_root']}/{benchmark}",
                resume=resume
            )

            # --- C. Load benchmark anchors as input evidence ---
            # MemoryManager owns output memory; this file contains the input anchors.
            anchor_memory = json.load(open(BENCHMARK_MEM_PATH))
            process_unknown(anchor_memory, method='all') # Preprocess unknown labels

            # --- D. MMG stage (Multi-modal Memory Generation) ---
            # Check for existing results when resuming
            if os.path.exists(memory_manager.memory_path) and False: # Set to False to force a new run
                logger.info("✅ MMG result exists, skipping generation.")
            elif mmg:
                logger.info("⚡ Starting MMG Rollback Process...")
                
                # Iterate over anchor frames
                video_track_states = {}
                sorted_anchors = sorted(anchor_memory.keys())
                for img_name in sorted_anchors:
                    img_path = os.path.join(INPUT_FOLDER, img_name)
                    anchor_data = anchor_memory[img_name]
                    actions = anchor_data['action']
                    
                    prev_evidence = None # Start of the evidence chain
                    
                    for raw_action in actions:
                        # 1. Normalize the action name
                        action_type = normalize_action(raw_action)
                        if action_type not in video_track_states:
                            # Create a state tracker for each new action category.
                            video_track_states[action_type] = TrackState(action = action_type, max_queues=20, memory_manager=memory_manager)
                        current_action_state = video_track_states[action_type]
                        existing_keys = [k for k in memory_manager.memory.keys() if k.startswith(action_type)]
                        cur_action_key = f"{action_type}_{len(existing_keys) + 1}"

                        logger.info(f"🎬 Processing Anchor: {img_name} -> {action_type} (Key: {cur_action_key})")

                        # 4. Run bidirectional temporal propagation
                        # The memory manager handles saving, merging, and cleaning internally.
                        
                        # Backward
                        prev_evidence = rollback_for_action(
                            dataset=args.dataset,
                            detector=detector,
                            memory_manager=memory_manager, # Pass the memory manager
                            direction='backward',
                            action=action_type,
                            cur_action=cur_action_key,
                            appearance='cache',
                            img_path=img_path,
                            VID_NAME=VID_NAME,
                            CROP_DIR=CROP_DIR,
                            STATS=STATS,
                            result_root=f"{CONFIG['result_root']}/{benchmark}",
                            prev_evidence=prev_evidence,
                            global_state=current_action_state,
                            max_fail_streak=3
                        )

                        # Forward
                        # Reset state
                        rollback_for_action(
                            dataset=args.dataset,
                            detector=detector,
                            memory_manager=memory_manager,
                            direction='forward',
                            action=action_type,
                            cur_action=cur_action_key, # Backward propagation may merge events and change the key; this uses the simplified handling.
                            appearance='cache',
                            img_path=img_path,
                            VID_NAME=VID_NAME,
                            CROP_DIR=CROP_DIR,
                            STATS=STATS,
                            result_root=f"{CONFIG['result_root']}/{benchmark}",
                            prev_evidence=prev_evidence, # Continue the evidence chain
                            global_state=current_action_state,
                            max_fail_streak=3
                        )

            # --- E. EMR stage (Evolutionary Memory Refinement) ---
            if True:
                logger.info("🧹 Starting EMR Cleaning...")
                # EMR receives paths so that its refinement logic remains independent.
                EMR(result_root=f"{CONFIG['result_root']}/{benchmark}",
                    vid_name=VID_NAME, 
                    version=VERSION, 
                    mem_path=memory_manager.memory_path, # Use the path supplied by the memory manager
                    threshold=0.5, 
                    folder=memory_manager.save_dir
                )

            # --- F. Evaluate and record results ---
            duration = time.time() - start_time
            logger.info(f"🏁 Processing Finished. Duration: {duration:.2f}s")

            # Compute AUC
            auc_base, auc_model, auc_final = evaluate_video(
                config=CONFIG,                  # Pass the complete configuration dictionary
                vid_name=VID_NAME,
                duration=duration,
                STATS=STATS,
                version=CONFIG["version_suffix"], # Use the version suffix
                mode=CONFIG["clean_mode"]         # Use the refinement mode
            )

            # _, _ , auc_new_final = evaluate_video(
            #     config=CONFIG,                  # Pass the complete configuration dictionary
            #     vid_name=VID_NAME,
            #     duration=duration,
            #     STATS=STATS,
            #     version=CONFIG["version_suffix"], # Use the version suffix
            #     mode='emr_new_2'        # Use the refinement mode
            # )
                        
            # Compute the relative improvement
            imp_val = (auc_final - auc_base) / auc_base if auc_base > 1e-6 else 0.0
            
            # Write to CSV
            new_row = {
                "vid_name": VID_NAME,
                f"auc_base({benchmark})": auc_base,
                "auc_OurModel(original)": auc_model,
                "auc_OurModel(Processed)": auc_final,
                "Improved": f"{imp_val * 100:.4f}%",
                "Generated_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            # Update the DataFrame; this simple script does not provide thread safety.
            vid_df = pd.concat([vid_df, pd.DataFrame([new_row])], ignore_index=True)
            vid_df.sort_values(by="vid_name", inplace=True)
            vid_df.to_csv(metrics_path, index=False)
            logger.info(f"📊 Metrics updated for {VID_NAME}")

        except KeyboardInterrupt:
            print(f"\n🛑 User Interrupted processing {VID_NAME}. Exiting...")
            break
        except Exception as e:
            print(f"❌ Error processing {VID_NAME}:")
            traceback.print_exc()
            # Optional: send an alert email
            time.sleep(30) # Pause before continuing

    # --- G. Global evaluation ---
    print("\n🌐 Calculating Global Metrics...")
    final_df, auc_df = evaluate_vad_results(args.dataset, benchmark, VERSION)
