import os
import numpy as np
import json
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from datetime import datetime
from logger import get_logger
import glob
import smtplib
from email.mime.text import MIMEText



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
    
def clean_result(vid_name):
    logger = get_logger(vid_name)

    folder = f"/data0/data/yhc/new_folder/selfmodify/GroundingDINOresult/crop/{vid_name}/result"
    deleted = 0

    # =============================
    # 1) 删除所有 jpg（含子目录）
    # =============================
    for f in glob.glob(os.path.join(folder, "**/*.jpg"), recursive=True):
        os.remove(f)
        deleted += 1

    # =============================
    # 2) 删除空的文件夹（从最深层开始）
    # =============================
    removed_dirs = 0
    for root, dirs, files in os.walk(folder, topdown=False):
        # 跳过 result 根目录
        if root == folder:
            continue
        if not dirs and not files:  # 空文件夹
            os.rmdir(root)
            removed_dirs += 1

    logger.info(
        f"[clean_result] 已删除 {deleted} 张 jpg，移除 {removed_dirs} 个空子文件夹 → {folder}"
    )


import matplotlib.pyplot as plt
from PIL import Image

def save_bbox_crop(img_path, bbox, label=None, save_path=None, expand_ratio=0.5):
    """
    根据 bbox 裁图并保存到 save_path。
    对 'person' 类，可自动扩张裁剪框，使裁得更宽松。
    expand_ratio 表示上下左右扩张比例（默认 50%）
    """

    if bbox is None:
        print("❌ bbox 是 None，无法裁剪。")
        return

    if save_path is None:
        raise ValueError("❌ 请提供 save_path！")

    img = Image.open(img_path)
    W, H = img.size

    x1, y1, x2, y2 = map(int, bbox)

    if label == "person":
        # 扩张比例
        w = x2 - x1
        h = y2 - y1

        dx = int(w * expand_ratio)
        dy = int(h * expand_ratio)

        # 扩张 bbox
        x1 -= dx
        x2 += dx
        y1 -= dy
        y2 += dy

        # 边界检查
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W - 1, x2)
        y2 = min(H - 1, y2)

    # 裁剪
    crop = img.crop((x1, y1, x2, y2))

    # 保存
    crop.save(save_path)



def is_frame_revised_by_prefix(cur_action, prev_path, new_memory):
    """
    判断 prev_path 是否已经被与 cur_action 前缀一致的事件修正过（按中心区间判断）。
    """

    # 当前动作的前缀，例如 skateboard_3 → skateboard
    prefix = cur_action.split("_")[0]

    # 从 prev_path 中提取帧号：例如 xxx_023.jpg → 23
    try:
        prev_frame_id = int(os.path.basename(prev_path)[-7:-4])
    except:
        return False  # 没法提取帧号就不认为修正过

    # 遍历 new_memory 中所有与 prefix 一致的事件
    for key, info in new_memory.items():
        if not key.startswith(prefix):
            continue

        period = info.get("period", [])
        if not period:
            continue

        # ===== 获取该事件的起止帧号 =====
        frame_ids = []
        for p in period:
            try:
                fid = int(os.path.basename(p)[-7:-4])
                frame_ids.append(fid)
            except:
                continue

        if not frame_ids:
            continue

        start_f = min(frame_ids)
        end_f = max(frame_ids)

        # ===== 判断当前帧是否落在事件区间内 =====
        if start_f <= prev_frame_id <= end_f:
            return True

    return False

def sort_key_event(item):
    """
    item: (key, value)
    key 形如 running_3, skateboard_10
    返回排序依据：(前缀, 数字)
    """
    key = item[0]
    parts = key.split("_")

    prefix = parts[0]
    try:
        idx = int(parts[1])
    except:
        idx = 999999  # 兜底

    return (prefix, idx)





def send_email(content="你好，这是一封来自Python的测试邮件。"):
    sender = "2295139147@qq.com"
    password = "aecmurmkybbcdjig"   # QQ邮箱生成的授权码
    receiver = sender

    msg = MIMEText(content, "plain", "utf-8")
    msg["Subject"] = "脚本运行异常通知"
    msg["From"] = sender
    msg["To"] = receiver

    try:
        server = smtplib.SMTP_SSL("smtp.qq.com", 465)
        server.login(sender, password)
        server.sendmail(sender, [receiver], msg.as_string())
        server.quit()
        print("✅ 邮件发送成功！")
    except Exception as e:
        print(f"❌ 邮件发送失败：{e}")

