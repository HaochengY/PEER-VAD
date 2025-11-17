import os
import numpy as np
import json
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from datetime import datetime
from logger import get_logger


def get_tol(length, l_bar=175):
    e_min = 1
    alpha = 42
    e_max = 10
    e = e_min + alpha * np.log(1 + length/l_bar)
    return min(int(round(e)), e_max)


def find_last_frame(img_path):
    """找到上一帧文件路径"""
    folder, name = os.path.split(img_path)
    stem, ext = os.path.splitext(name)
    prev = int(stem) - 1
    prev_path = os.path.join(folder, f"{prev:03d}{ext}")
    return prev_path if os.path.exists(prev_path) else None

def find_next_frame(img_path):
    """找到上一帧文件路径"""
    folder, name = os.path.split(img_path)
    stem, ext = os.path.splitext(name)
    prev = int(stem) + 1
    prev_path = os.path.join(folder, f"{prev:03d}{ext}")
    return prev_path if os.path.exists(prev_path) else None



def evaluate_video(VERSION, STATS, vid_name, duration, mode=None):
    logger = get_logger(vid_name)
    try:
        # 路径定义
        df_path = f"/data0/data/yhc/new_folder/selfmodify/df_dict/{vid_name}.csv"
        if not mode:
            json_path = f"/data0/data/yhc/new_folder/selfmodify/resource/result/{vid_name}/original_memory_{vid_name}_{VERSION}.json"
        else:
            json_path = f"/data0/data/yhc/new_folder/selfmodify/resource/result/{vid_name}/{mode}_memory_{vid_name}_{VERSION}.json"

        out_dir = f"/data0/data/yhc/new_folder/selfmodify/resource/result/{vid_name}"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"metrics_{VERSION}.txt")

        # 1️⃣ 读取数据
        df = pd.read_csv(df_path)
        res = json.load(open(json_path))
        # anomaly = list(res.keys())[0]
        pred = []
        for k,v in res.items():
            pred.extend(v['period'])
        pred = sorted(list(set(pred)))

        # 2️⃣ 提取 pred2 对应帧
        pred_files = []
        for p in pred:
            parts = p.split("/")
            vid = parts[-2]      
            frame = parts[-1]   
            formatted = f"{vid}_{frame}"  
            pred_files.append(formatted)

        df["pred2"] = df["frame"].apply(lambda x: 1 if x in pred_files else 0)

        # 3️⃣ 转换类型
        for col in ["label", "pred", "pred2"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # === 4️⃣ 计算 AUC ===
        try:
            auc_pred = roc_auc_score(df["label"], df["pred"])
        except Exception as e:
            print(f"⚠️ AUC_pred 计算失败：{e}")
            auc_pred = 0

        try:
            auc_pred2 = roc_auc_score(df["label"], df["pred2"])
        except Exception as e:
            print(f"⚠️ AUC_pred2 计算失败：{e}")
            auc_pred2 = 0

        # === 5️⃣ 计算混淆矩阵 ===
        try:
            cm_pred = confusion_matrix(df["label"], (df["pred"] >= 0.5).astype(int))
        except Exception as e:
            print(f"⚠️ cm_pred 计算失败：{e}")
            cm_pred = None

        try:
            cm_pred2 = confusion_matrix(df["label"], df["pred2"])
        except Exception as e:
            print(f"⚠️ cm_pred2 计算失败：{e}")
            cm_pred2 = None

        # === 6️⃣ 分类报告 ===
        try:
            report_pred = classification_report(
                df["label"],
                (df["pred"] >= 0.5).astype(int),
                digits=4,
                zero_division=0
            )
        except Exception as e:
            print(f"⚠️ report_pred 计算失败：{e}")
            report_pred = None

        try:
            report_pred2 = classification_report(
                df["label"],
                df["pred2"],
                digits=4,
                zero_division=0
            )
        except Exception as e:
            print(f"⚠️ report_pred2 计算失败：{e}")
            report_pred2 = None
        try:
            # --- 原始分数 ---
            raw_pred = df["pred"].astype(float)
            raw_pred2 = df["pred2"].astype(float)
            # --- 指数加权平滑 (EWMA) ---
            smooth_pred = raw_pred.ewm(span=10, adjust=True).mean()
            smooth_pred2 = raw_pred2.ewm(span=10, adjust=True).mean()
        # --- 计算 AUC ---
            auc_smooth_pred = roc_auc_score(df["label"], smooth_pred)
            auc_smooth_pred2 = roc_auc_score(df["label"], smooth_pred2)
        except Exception as e:
            print(f"⚠️ Smooth AUC 计算失败：{e}")
        # 6️⃣ 写出结果
        with open(out_path, "w") as f:
            f.write(f"📊 Evaluation for {vid_name}\n")
            f.write(f"🕒 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f'调用LLM: {STATS["INVOKE_LLM"]} 次，耗时 {STATS["LLM_TIME"]:.2f}s，平均耗时 {STATS["LLM_TIME"]/STATS["INVOKE_LLM"] if STATS["INVOKE_LLM"] else 0:.2f}s\n')
            f.write(f'调用GroundingDINO: {STATS["INVOKE_DINO"]} 次，耗时 {STATS["DINO_TIME"]:.2f}s，平均耗时 {STATS["DINO_TIME"]/STATS["INVOKE_DINO"] if STATS["INVOKE_DINO"] else 0:.2f}s\n')
            f.write(f"🕒 Cost Time: {duration}\n")
            f.write("="*50 + "\n\n")
            f.write(f"AUC (label vs pred):  {auc_pred:.4f}\n")
            f.write(f"AUC (label vs smoothed pred):  {auc_smooth_pred:.4f}\n")
            f.write(f"AUC (label vs pred2): {auc_pred2:.4f}\n\n")
            f.write(f"AUC (label vs smoothed pred2):  {auc_smooth_pred2:.4f}\n")

            f.write("="*50 + "\n")
            f.write("Confusion Matrix (pred):\n")
            f.write(f"{cm_pred}\n\n")
            f.write("Confusion Matrix (pred2):\n")
            f.write(f"{cm_pred2}\n\n")
            f.write("="*50 + "\n")
            f.write("Classification Report (pred):\n")
            f.write(report_pred + "\n")
            f.write("Classification Report (pred2):\n")
            f.write(report_pred2 + "\n")

        logger.info(f"✅ Done! Results saved to {out_path}")
        if not mode:
            df.to_csv(os.path.join(out_dir, f"detailed_results_{VERSION}.csv"), index=False)
            logger.info(f"AUC: pred={auc_pred:.4f}, pred2={auc_pred2:.4f}")
        else:
            df.to_csv(os.path.join(out_dir, f"detailed_{mode}_results_{VERSION}.csv"), index=False)
            logger.info(f"AUC ({mode}): pred={auc_pred:.4f}, pred2={auc_pred2:.4f}")          
        return auc_pred, auc_smooth_pred, auc_pred2, auc_smooth_pred2

    except Exception as e:
        logger.info(f"❌ Error in evaluating {vid_name}: {e}")
        return -1, -1
    