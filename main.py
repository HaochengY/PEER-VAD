from paths import DATA_ROOT, DINO_PYTHON, DINO_ROOT, QWEN_MODEL, WORK_ROOT
import json
import math
import torch
from PIL import Image
from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration,AutoTokenizer
import os
import shutil
import time
import traceback
import logging
from datetime import datetime
import glob
import warnings
from PIL import Image
import pandas as pd
from huisu import *
from logger import setup_logger, get_logger
from checker import *
from emr import EMR
from utils import evaluate_vad_results, process_unknown

if __name__ == "__main__":
    benchmark = 'ar'
    VERSION = f'{benchmark}_v6'
    clean_mode = 'emr'
    model_name = f"{QWEN_MODEL}"
    processor = Qwen2VLProcessor.from_pretrained(model_name, trust_remote_code=True,use_fast=False)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    mmg = True
    usr_ = False
    emr_ = True
    tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # ==== Global path configuration ====
    # Grounding paths and arguments are handled by invoke_grounding.
    metrics_path = f"{WORK_ROOT}/resource/auc_result/{benchmark}/overall_metrics_{VERSION}.csv"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    # Read the existing file, or create a new table.
    if os.path.exists(metrics_path):
        vid_df = pd.read_csv(metrics_path)
    else:
        vid_df = pd.DataFrame(columns=["vid_name", f"auc_base({benchmark})", "auc_OurModel(original)", "auc_OurModel(Processed)", "Improved", "Generated_time"])

    import numpy as np
    vid_list = np.load("file_list.npy", allow_pickle=True).tolist()
    flagg = True
    debug_dict = {}
    for VID_NAME in vid_list:
        if VID_NAME not in ["01_0141"]:
            continue
        # logger, log_file = setup_logger(VID_NAME, VERSION, benchmark)
# 
        try:
            STATS = {
            "INVOKE_DINO": 0,
            "DINO_TIME": 0.0,
            "INVOKE_LLM": 0,
            "LLM_TIME": 0.0
            }
            existed_vid = vid_df['vid_name'].tolist()
            if VID_NAME in existed_vid:
                print(f"{VID_NAME} existed!")
                # continue
            # CROP_DIR = f"/path/to/your/peer_vad_workspace/GroundingDINOresult/crop/{VID_NAME}"
            CROP_DIR = f"{DATA_ROOT}/shanghaitech/selfmodify/crop/{VID_NAME}"
            
            INPUT_FOLDER = f"{DATA_ROOT}/shanghaitech/testing/frames/{VID_NAME}"

            # ==== Initialize logging ====
            # Dedicated logger
            logger,log_file = setup_logger(VID_NAME, VERSION, benchmark)

            logger.info(f"🚀 Start processing video {VID_NAME} at {log_file}")
            start_time = time.time()
            logger.info(f"Start Time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            logger.info(f"Input folder: {INPUT_FOLDER}")
            logger.info(f"Crop dir: {CROP_DIR}")

            new_memory = {}

            max_fail_streak = 3  # Allow three consecutive failures
            missed_frames = []  # Keep these frame paths temporarily and restore them if detection resumes.
            memory = json.load(open(f"{WORK_ROOT}/benchmark_memory/{benchmark}_mem_4/{benchmark}_res_{VID_NAME}.json"))
            # Update: check every unknown action encountered in this video.
            process_unknown(memory, method='all')

            unknown_list = []
            retrived = set()
            if False:
            # if os.path.exists(f"/path/to/your/peer_vad_workspace/resource/result/{benchmark}/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"):
                mmg_finished = True
                logger.info("MMG is complete; continue directly to EMR.")
            else:
                clean_result(VID_NAME)
                mmg_finished = False
            # mmg_finished = False # MMG debugging switch

            if mmg and not mmg_finished:
                for img_name in memory.keys():
                    prev_evidence = None
                    img_path = os.path.join(INPUT_FOLDER, img_name)
                    logger.info(f"Processing: {img_path}")
                    frame_name = img_path.split(".")[0][-3:]
                    behaviour = memory[img_name]
                    fail_count = 0
                    actions = behaviour['action']
                    detect_flag = False
                    for action in actions:
                        if is_frame_revised_by_prefix(action, img_path, new_memory):
                            logger.info(f"{img_path} has already been revised by another {action.split('_')[0]} event, skip.")
                            continue
                        missed_frames.clear()
                        if detect_flag:
                            logger.info(f"Anomaly already detected in this frame, skipping further checks.")
                            continue
                        action = normalize_action(action, img_path, VID_NAME)
                        if not action:
                            continue
                        action_key = get_key(new_memory, action)

                        if action == 'unknown':
                            unknown_list.append(img_name)
                            logger.info(f"Unknown action found in {img_name}, skipping.")
                            continue
                        appearance = 'cache'
                        logger.info(f"Processing frame {frame_name} with action :{action}")
                        # check_flag = verify_anchor(VID_NAME, CROP_DIR, STATS, model, tokenizer, processor, img_path, action)
                        # if not check_flag:
                        #     continue
                        evidence_path = None
                        # cur_action, new_memory,_,max_fail_streak = upload_memory(new_memory,img_name,evidence_path, action_key, VID_NAME, VERSION)
                        cur_action = action_key
                        # 2️⃣ Propagate backward
                        stop_flag, prev_evidence, max_fail_streak, new_memory = rollback_for_action(   
                                                                    mode='mmg',
                                                                    model=model,
                                                                    tokenizer=tokenizer,
                                                                    processor=processor,
                                                                    direction='backward',
                                                                    action=action,
                                                                    cur_action=cur_action,
                                                                    appearance=appearance,
                                                                    img_path=img_path,
                                                                    VID_NAME=VID_NAME,
                                                                    VERSION=VERSION,
                                                                    CROP_DIR=CROP_DIR,
                                                                    STATS = STATS,
                                                                    benchmark=benchmark,
                                                                    memory=memory,
                                                                    new_memory=new_memory,
                                                                    start_frame=None,
                                                                    end_frame=None,
                                                                    prev_evidence=prev_evidence,
                                                                    max_fail_streak=max_fail_streak,
                                                                    rollback_frames=200)
                        # Propagate forward
                        missed_frames.clear()
                        current_path = img_path
                        fail_count = 0
                        stop_flag, prev_evidence, max_fail_streak, new_memory = rollback_for_action(   
                                                                    mode='mmg',
                                                                    model=model,
                                                                    tokenizer=tokenizer,
                                                                    processor=processor,
                                                                    direction='forward',
                                                                    action=action,
                                                                    cur_action=cur_action,
                                                                    appearance=appearance,
                                                                    img_path=img_path,
                                                                    VID_NAME=VID_NAME,
                                                                    VERSION=VERSION,
                                                                    CROP_DIR=CROP_DIR,
                                                                    STATS = STATS,
                                                                    benchmark=benchmark,
                                                                    memory=memory,
                                                                    new_memory=new_memory,
                                                                    start_frame=None,
                                                                    end_frame=None,
                                                                    prev_evidence=prev_evidence,
                                                                    max_fail_streak=max_fail_streak,
                                                                    rollback_frames=200)
            if emr_:
                mem_path = f"{WORK_ROOT}/resource/result/{benchmark}/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"

                EMR(vid_name = VID_NAME, version=VERSION, mem_path=mem_path, 
                    threshold = 0.5, folder=f"{WORK_ROOT}/resource/result/{benchmark}/{VID_NAME}")

            end_time = time.time()
            duration = end_time - start_time
            logger.info(f"End Time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            logger.info(f"Processing finished in {duration:.2f} seconds.")

            auc_base, auc_model, auc_final = evaluate_video(VERSION, STATS, benchmark, VID_NAME, duration, clean_mode)
            if auc_base > 1e-6:  # Treat values above this tolerance as nonzero.
                improvement = (auc_final - auc_base) / auc_base
            else:
                improvement = 0.0  # If the baseline is zero, the relative improvement is undefined; record zero.
            improved_str = f"{improvement * 100:.4f}%"
            new_row = pd.DataFrame([{
                "vid_name": VID_NAME,
                f"auc_base({benchmark})": auc_base,
                "auc_OurModel(original)": auc_model,
                "auc_OurModel(Processed)": auc_final,
                "Improved": improved_str,
                "Generated_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            }])
            vid_df = pd.concat([vid_df, new_row], ignore_index=True)
            vid_df = vid_df.sort_values(by="vid_name").reset_index(drop=True)
            vid_df.to_csv(metrics_path, index=False)  
        except KeyboardInterrupt:
            print(f"🛑 KeyboardInterrupt received; processing video {VID_NAME} has stopped.")
            # original_mem = f"/path/to/your/peer_vad_workspace/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"
            # if os.path.exists(original_mem):
            #     os.remove(original_mem)
            #     print(f"🗑️ Deleted: {original_mem}")
            # else:
            #     print(f"No {original_mem}")

            raise ValueError
        except Exception as e:
            print(f"⚠️ Processing failed for {VID_NAME}. Details:")
            traceback.print_exc()  # ✅ Print the full traceback, including file names and line numbers.
            # Capture the complete traceback
            # original_mem = f"/path/to/your/peer_vad_workspace/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"

            error_message = traceback.format_exc()
            # Send an email notification
            # send_email(f"Processing video {VID_NAME} failed.\n\nError details:\n{error_message}")
            time.sleep(30)


    final_df, auc_df = evaluate_vad_results(benchmark, VERSION)
