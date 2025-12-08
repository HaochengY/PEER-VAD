import json
import os
import time
import torch
import pandas as pd
import numpy as np
import traceback
from datetime import datetime
from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration, AutoTokenizer

# === 引入我们重构的模块 ===
# 假设这些类定义在 core_modules.py 或对应文件中
from model.anomaly_detector import AnomalyDetector
from model.memory_manager import MemoryManager
from model.track_state import TrackState

from model.logic_flow import rollback_for_action, normalize_action 
from logger import setup_logger


from utils import evaluate_vad_results, process_unknown
from emr import EMR
# 假设 evaluate_video 还在 utils 或原始文件中
from utils import evaluate_video 
from ultralytics import YOLO
# ==== 全局配置 ====
CONFIG = {
    "benchmark": 'stgnf',
    "version_suffix": 'v8',
    "clean_mode": 'emr_new_2',
    "model_path": "/data0/data/yhc/paper_fuxian/AnomalyRuler/get_data/Qwen2-VL-7B",
    "yolo_path": "/data0/data/yhc/new_folder/methods/RAFT/yolov10l.pt",
    "base_data_dir": "/data1/yhc/dataset/shanghaitech",
    "vid_list_file": "file_list.npy",
    "speed_dict_path": "/data0/data/yhc/new_folder/selfmodify/final_merged_speed_analysis_smoothed.json",
    
    "result_root": "/data1/yhc/dataset/shanghaitech/selfmodify/result", # 结果输出根目录
    "df_dict_root": "/data0/data/yhc/new_folder/selfmodify/df_dict",       # GT CSV 文件夹
    "stgnf_path": "/data0/data/yhc/new_folder/selfmodify/stg_nf.csv"       # STG-NF 分数文件
}

def load_models():
    """全局只加载一次大模型"""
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
    yolo_model = YOLO(CONFIG["yolo_path"]) # 加载一次
    yolo_model.to("cuda")
    print("✅ YOLO Loaded.")
    return model, processor, tokenizer, yolo_model

if __name__ == "__main__":
    # 1. 基础设置
    benchmark = CONFIG["benchmark"]
    VERSION = f'{benchmark}_{CONFIG["version_suffix"]}'
    MEM_VERSION = '4'
    # 2. 加载模型 (Loop 外)
    model, processor, tokenizer, yolo_model = load_models()
    
    # 3. 准备 Metrics CSV
    metrics_path = f"{CONFIG['result_root']}/auc_result/{benchmark}/overall_metrics_{VERSION}.csv"
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    
    if os.path.exists(metrics_path):
        vid_df = pd.read_csv(metrics_path)
    else:
        vid_df = pd.DataFrame(columns=["vid_name", f"auc_base({benchmark})", "auc_OurModel(original)", "auc_OurModel(Processed)", "Improved", "Generated_time"])

    # 4. 读取视频列表
    vid_list = np.load(CONFIG["vid_list_file"], allow_pickle=True).tolist()
    
    # ==========================================
    # 🎬 视频处理主循环
    # ==========================================
    for VID_NAME in vid_list:
        # 调试过滤器
        if VID_NAME not in ["01_0141"]: 
            # continue
            pass
        debug_emr = True
        if debug_emr:
            resume = True
            mmg = False
        else:
            resume = False
            mmg = True
        # 跳过已处理
        if VID_NAME in vid_df['vid_name'].tolist():
            print(f"⏭️ {VID_NAME} existed, skipping.")
            # continue 



        try:
            # --- A. 环境初始化 ---
            logger, log_file = setup_logger(VID_NAME, VERSION, benchmark)
            logger.info(f"🚀 Start processing video {VID_NAME}")
            start_time = time.time()

            # 路径定义
            CROP_DIR = f"{CONFIG['base_data_dir']}/selfmodify/crop/{VID_NAME}"
            INPUT_FOLDER = f"{CONFIG['base_data_dir']}/testing/frames/{VID_NAME}"
            BENCHMARK_MEM_PATH = f"/data0/data/yhc/new_folder/selfmodify/benchmark_memory/{benchmark}_mem_{MEM_VERSION}/{benchmark}_res_{VID_NAME}.json"
            logger.info(f"Using Memory:{BENCHMARK_MEM_PATH}")
            # 统计字典
            STATS = {
                "INVOKE_DINO": 0, "DINO_TIME": 0.0,
                "INVOKE_LLM": 0, "LLM_TIME": 0.0
            }

            # --- B. 实例化三大核心对象 ---
            # 1. Detector (负责看)
            detector = AnomalyDetector(
                vid_name=VID_NAME,
                model=model,
                yolo_model=yolo_model,
                tokenizer=tokenizer,
                processor=processor,
                stats=STATS,
                # crop_dir=CROP_DIR,
                speed_dict_path=CONFIG["speed_dict_path"], 
            )
            
            
            # 3. Memory Manager (负责记)
            memory_manager = MemoryManager(
                vid_name=VID_NAME,
                benchmark=benchmark,
                version=VERSION,
                result_root=f"{CONFIG['result_root']}/{benchmark}",
                resume=resume
            )

            # --- C. 加载 Benchmark Anchors (作为输入的线索) ---
            # 注意：MemoryManager 管理的是输出的 memory，这里读的是输入的 anchors
            anchor_memory = json.load(open(BENCHMARK_MEM_PATH))
            process_unknown(anchor_memory, method='all') # 预处理 unknown 标签

            # --- D. MMG 流程 (Multi-modal Memory Generation) ---
            # 检查是否已存在结果 (断点续传逻辑)
            if os.path.exists(memory_manager.memory_path) and False: # 强制重跑设为 False
                logger.info("✅ MMG result exists, skipping generation.")
            elif mmg:
                logger.info("⚡ Starting MMG Rollback Process...")
                
                # 遍历 Anchor 帧
                video_track_states = {}
                sorted_anchors = sorted(anchor_memory.keys())
                for img_name in sorted_anchors:
                    img_path = os.path.join(INPUT_FOLDER, img_name)
                    anchor_data = anchor_memory[img_name]
                    actions = anchor_data['action']
                    
                    prev_evidence = None # 证据链起点
                    
                    for raw_action in actions:
                        # 1. 归一化动作名称
                        action_type = normalize_action(raw_action)
                        if action_type not in video_track_states:
                            # 针对每个新动作类别，创建一个新的状态追踪器
                            video_track_states[action_type] = TrackState(action = action_type, max_queues=20, memory_manager=memory_manager)
                        current_action_state = video_track_states[action_type]
                        existing_keys = [k for k in memory_manager.memory.keys() if k.startswith(action_type)]
                        cur_action_key = f"{action_type}_{len(existing_keys) + 1}"

                        logger.info(f"🎬 Processing Anchor: {img_name} -> {action_type} (Key: {cur_action_key})")

                        # 4. 执行双向回溯
                        # 这里的 memory_manager 会在内部自动处理 save, merge, clean
                        
                        # Backward
                        prev_evidence = rollback_for_action(
                            detector=detector,
                            memory_manager=memory_manager, # 传入 Manager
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
                        # 重置状态
                        rollback_for_action(
                            detector=detector,
                            memory_manager=memory_manager,
                            direction='forward',
                            action=action_type,
                            cur_action=cur_action_key, # 注意：Backward 可能发生了合并，key 可能变了，这里简化处理
                            appearance='cache',
                            img_path=img_path,
                            VID_NAME=VID_NAME,
                            CROP_DIR=CROP_DIR,
                            STATS=STATS,
                            result_root=f"{CONFIG['result_root']}/{benchmark}",
                            prev_evidence=prev_evidence, # 延续证据
                            global_state=current_action_state,
                            max_fail_streak=3
                        )

            # --- E. EMR 流程 (Evolutionary Memory Refinement) ---
            if True:
                logger.info("🧹 Starting EMR Cleaning...")
                # EMR 函数现在只需要路径，逻辑保持独立
                EMR(result_root=f"{CONFIG['result_root']}/{benchmark}",
                    vid_name=VID_NAME, 
                    version=VERSION, 
                    mem_path=memory_manager.memory_path, # 直接从 manager 拿路径
                    threshold=0.5, 
                    folder=memory_manager.save_dir
                )

            # --- F. 评估与记录 ---
            duration = time.time() - start_time
            logger.info(f"🏁 Processing Finished. Duration: {duration:.2f}s")

            # 计算 AUC
            auc_base, auc_model, auc_final = evaluate_video(
                config=CONFIG,                  # 传入整个配置字典
                vid_name=VID_NAME,
                duration=duration,
                STATS=STATS,
                version=CONFIG["version_suffix"], # 取 v6
                mode=CONFIG["clean_mode"]         # 取 emr
            )

            _, _ , auc_new_final = evaluate_video(
                config=CONFIG,                  # 传入整个配置字典
                vid_name=VID_NAME,
                duration=duration,
                STATS=STATS,
                version=CONFIG["version_suffix"], # 取 v6
                mode='emr_new_2'        # 取 emr
            )
                        
            # 计算提升率
            imp_val = (auc_final - auc_base) / auc_base if auc_base > 1e-6 else 0.0
            
            # 写入 CSV
            new_row = {
                "vid_name": VID_NAME,
                f"auc_base({benchmark})": auc_base,
                "auc_OurModel(original)": auc_model,
                "auc_OurModel(Processed)": auc_final,
                "auc_OurModel(Processed)(NEW EMR)": auc_new_final,

                "Improved": f"{imp_val * 100:.4f}%",
                "Generated_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            # 更新 DataFrame (线程不安全，但这只是简单脚本)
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
            # 可选：发送报警邮件
            time.sleep(30) # 冷却一下

    # --- G. 全局评估 ---
    print("\n🌐 Calculating Global Metrics...")
    final_df, auc_df = evaluate_vad_results(benchmark, VERSION)