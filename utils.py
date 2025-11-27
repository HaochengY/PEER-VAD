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


import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report

def evaluate_video(VERSION, STATS, benchmark, vid_name, duration, mode=None):
    logger = get_logger(vid_name)
    
    # 定义 STG-NF 原始分数路径 (根据你之前的上下文)
    if benchmark == 'stgnf':
        stgnf_path = "/data0/data/yhc/new_folder/selfmodify/stg_nf.csv"
    
    try:
        # 路径定义
        base_dir = f"/data0/data/yhc/new_folder/selfmodify/resource/result/{benchmark}/{vid_name}"
        df_path = f"/data0/data/yhc/new_folder/selfmodify/df_dict/{vid_name}.csv"
        
        if not mode:
            json_path = os.path.join(base_dir, f"original_memory_{vid_name}_{VERSION}.json")
            out_csv_name = f"detailed_results_{VERSION}.csv"
        else:
            json_path = os.path.join(base_dir, f"{mode}_memory_{vid_name}_{VERSION}.json")
            out_csv_name = f"detailed_{mode}_results_{VERSION}.csv"

        os.makedirs(base_dir, exist_ok=True)
        out_txt_path = os.path.join(base_dir, f"metrics_{VERSION}.txt")
        out_csv_path = os.path.join(base_dir, out_csv_name)

        # 1️⃣ 读取基础 Dataframe
        if not os.path.exists(df_path):
            logger.error(f"❌ DF path not found: {df_path}")
            return -1, -1, -1
            
        df = pd.read_csv(df_path)

        # 2️⃣ 获取 Baseline Score (STG-NF / real_pred)
        # 默认使用 df 自身的 pred 作为兜底
        df["real_pred"] = pd.to_numeric(df["pred"], errors='coerce').fillna(0)
        
        try:
            if benchmark == 'stgnf' and os.path.exists(stgnf_path):
                stg_full = pd.read_csv(stgnf_path)
                # 假设 stg_nf.csv 的 frame 列格式为 "vid_name/img_xxxxx.jpg"
                # 筛选属于当前 vid_name 的行
                matched_stg = stg_full[stg_full["frame"].str.contains(f"{vid_name}_", regex=False)]
                
                if not matched_stg.empty:
                    matched_stg = matched_stg.sort_values("frame").reset_index(drop=True)
                    # 简单的长度对齐逻辑
                    if len(matched_stg) == len(df):
                        df["real_pred"] = matched_stg["norm_score"].values
                    elif len(matched_stg) == len(df) - 1:
                        # 头部补0
                        padded = [0.0] + matched_stg["norm_score"].tolist()
                        df["real_pred"] = padded
                    else:
                        logger.warning(f"⚠️ STG-NF length mismatch: {len(matched_stg)} vs {len(df)}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to load STG-NF scores: {e}")

        # 3️⃣ 获取 Model Output (pred2 from JSON)
        try:
            with open(json_path, 'r') as f:
                res = json.load(f)
            
            pred_frames = []
            for k, v in res.items():
                if 'period' in v:
                    pred_frames.extend(v['period'])
            pred_frames = set(pred_frames)

            # 构建 pred2 列: 格式化匹配 logic
            # 假设 df['frame'] 是文件名，而 json 里是完整路径
            # 我们构造一种通用的匹配键
            matched_indices = []
            for idx, row in df.iterrows():
                # 这里根据你实际的 json 格式调整。
                # 假设 json 里是 "01_001/img_001.jpg" 或类似的
                # 假设 df 里是 "img_001.jpg"
                # 最稳妥是把 row['frame'] 转换成和 json 一样的格式对比
                fname = row['frame'].split('_')[-1] # 只取文件名
                # 检查这个文件名是否出现在 json 的任何路径结尾
                is_anomaly = any(p.endswith(fname) for p in pred_frames)
                matched_indices.append(1 if is_anomaly else 0)
            
            df["pred2"] = matched_indices
            
        except Exception as e:
            logger.warning(f"⚠️ Failed to process JSON: {e}, setting pred2 to 0")
            df["pred2"] = 0

        # 4️⃣ 类型转换与 Final 计算
        df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0)
        df["real_pred"] = pd.to_numeric(df["real_pred"], errors="coerce").fillna(0)
        df["pred2"] = pd.to_numeric(df["pred2"], errors="coerce").fillna(0)

        # 计算 Final Pred (融合)
        # ⚠️ 请确保 compute_final_value 可用，否则使用下面简单的加权兜底
        if 'compute_final_value' in globals():
            df["final_pred"] = df.apply(lambda r: compute_final_value(r["pred2"], r["real_pred"]), axis=1)
        else:
            # 默认兜底逻辑：简单的加权或者取最大值
            df["final_pred"] = df["pred2"] * 0.5 + df["real_pred"] * 0.5

        # 5️⃣ 统一平滑 (Smoothing) - Span=10
        for col in ["real_pred", "pred2", "final_pred"]:
            df[f"{col}_smooth"] = df[col].ewm(span=10, adjust=True).mean()

        # 6️⃣ 计算 AUC 指标 (Baseline, Model, Final)
        auc_results = {}
        targets = {
            "Base (STG-NF)": "real_pred_smooth",
            "Model (Pred2)": "pred2_smooth", 
            "Final (Fused)": "final_pred_smooth"
        }

        if len(df["label"].unique()) >= 2:
            for name, col in targets.items():
                try:
                    auc_results[name] = roc_auc_score(df["label"], df[col])
                except:
                    auc_results[name] = 0.0
        else:
            logger.warning("⚠️ Only one class in labels, AUC=0")
            for name in targets:
                auc_results[name] = 0.0

        auc_base = auc_results["Base (STG-NF)"]
        auc_model = auc_results["Model (Pred2)"]
        auc_final = auc_results["Final (Fused)"]

        # 7️⃣ 生成报告 (Metrics.txt)
        with open(out_txt_path, "w") as f:
            f.write(f"📊 Evaluation for {vid_name} ({benchmark})\n")
            f.write(f"🕒 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"⏱️ Duration: {duration}\n")
            f.write(f"🔢 Stats: LLM={STATS.get('INVOKE_LLM',0)} ({STATS.get('LLM_TIME',0):.2f}s), "
                    f"DINO={STATS.get('INVOKE_DINO',0)} ({STATS.get('DINO_TIME',0):.2f}s)\n")
            f.write("="*50 + "\n\n")
            
            f.write("🏆 AUC Scores (Smoothed):\n")
            f.write(f"  🔹 Base (STG-NF): {auc_base:.4f}\n")
            f.write(f"  🔸 Model (Pred2): {auc_model:.4f}\n")
            f.write(f"  🚀 Final (Fused): {auc_final:.4f}\n\n")
            
            f.write("="*50 + "\n")
            # 简单的 Classification Report (基于 Final Pred Smooth > 0.5)
            try:
                # 这里的阈值0.5可能需要根据实际情况调整，或者不输出Report只看AUC
                binary_preds = (df["final_pred_smooth"] > 0.5).astype(int)
                report = classification_report(df["label"], binary_preds, digits=4, zero_division=0)
                f.write(f"Classification Report (Final Smooth > 0.5):\n{report}\n")
            except:
                f.write("Classification Report Failed.\n")

        # 8️⃣ 保存详细 CSV
        df.to_csv(out_csv_path, index=False)
        
        logger.info(f"✅ {vid_name} Done! Base={auc_base:.4f} | Model={auc_model:.4f} | Final={auc_final:.4f}")
        
        # 返回三个主要的平滑 AUC
        return auc_base, auc_model, auc_final

    except Exception as e:
        logger.error(f"❌ Critical Error in {vid_name}: {e}", exc_info=True)
        return 0, 0, 0


def clean_result(vid_name):
    logger = get_logger(vid_name)

    folder = f"/data1/yhc/dataset/shanghaitech/selfmodify/crop/{vid_name}/result"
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



def compute_final_value(pred2, real_pred):
    """
    Excel 逻辑：
    IF(pred2==1, 1,
        IF(real_pred<0.5, real_pred, 0)
    )
    """
    if pred2 == 1:
        return 1
    return real_pred if real_pred < 0.5 else 0



def evaluate_vad_results(benchmark, version="v13"):
    """
    Refactored Logic:
    1. 统一配置列名映射，消除重复代码。
    2. 简化数据对齐逻辑。
    3. 循环计算 Metrics。
    """
    
    # 1. 配置路径与常量
    base_dir = "/data0/data/yhc/new_folder/selfmodify/resource/result"
    root = os.path.join(base_dir, benchmark)
    stgnf_path = "/data0/data/yhc/new_folder/selfmodify/stg_nf.csv"
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"🔍 [Start] Scanning: {root}")
    
    # 2. 预加载原始 Benchmark 数据 (只加载一次)
    original_data_map = {}
    if benchmark == 'stgnf' and os.path.exists(stgnf_path):
        print("📖 Loading STG-NF original scores...")
        stg_df = pd.read_csv(stgnf_path)[["frame", "norm_score"]]
        # 优化：建立 folder -> df 的映射，避免在循环里反复 filter
        stg_df['folder'] = stg_df['frame'].apply(lambda x: x.split('/')[0] if '/' in x else x)
        original_data_map = {k: v.sort_values("frame").reset_index(drop=True) for k, v in stg_df.groupby("folder")}

    all_dfs = []
    auc_records = []

    # 定义需要计算的指标组 (Metric Name : Column Name)
    # 以后如果要加新指标，直接在这里加一行即可
    metric_config = {
        "auc_base_smooth": "real_pred_smooth",
        "auc_pred_smooth": "pred_smooth",
        "auc_final_smooth": "final_pred_smooth"
    }

    # 3. 遍历视频文件夹
    for folder in sorted(os.listdir(root)):
        csv_path = os.path.join(root, folder, f"detailed_emr_results_{version}.csv")
        if not os.path.isfile(csv_path):
            continue

        try:
            df = pd.read_csv(csv_path)
            
            # --- 核心逻辑 A: 获取 Baseline (real_pred) ---
            # 默认为当前预测值 (Fallback)
            base_scores = df["pred"].astype(float) 
            
            if benchmark == 'stgnf' and folder in original_data_map:
                matched = original_data_map[folder]
                if len(matched) == len(df):
                    base_scores = matched["norm_score"].astype(float)
                elif len(matched) == len(df) - 1:
                    # 补齐逻辑：前面补一个0
                    padded = [0.0] + matched["norm_score"].tolist()
                    base_scores = pd.Series(padded)
                else:
                    print(f"⚠️ Length mismatch {folder}: Orig={len(matched)}, Cur={len(df)} -> Fallback to pred")
            
            df["real_pred"] = base_scores

            # --- 核心逻辑 B: 计算融合分 ---
            # 假设 compute_final_value 已定义
            df["final_pred"] = df.apply(lambda r: compute_final_value(r["pred2"], r["real_pred"]), axis=1)

            # --- 核心逻辑 C: 批量平滑 ---
            # 定义：原始列 -> 平滑后列名
            smooth_map = {
                "real_pred": "real_pred_smooth",
                "pred2": "pred_smooth",
                "final_pred": "final_pred_smooth"
            }
            for src_col, target_col in smooth_map.items():
                df[target_col] = df[src_col].ewm(span=10, adjust=True).mean()

            df["vid_name"] = folder
            all_dfs.append(df)

            # --- 核心逻辑 D: 计算单视频 AUC ---
            if len(df["label"].unique()) >= 2:
                record = {"vid_name": folder}
                for metric, col in metric_config.items():
                    record[metric] = roc_auc_score(df["label"], df[col])
                
                # 打印日志 (可选：只打印 Final 简化屏幕输出)
                print(f"🎯 {folder}: Base={record['auc_base_smooth']:.4f} | Final={record['auc_final_smooth']:.4f}")
                auc_records.append(record)
            else:
                print(f"⚠️ {folder}: Labels valid? No.")

        except Exception as e:
            print(f"❌ Error processing {folder}: {e}")

    # 4. 合并与全局计算
    if not all_dfs:
        print("⚠️ No results found.")
        return None, None

    final_df = pd.concat(all_dfs, ignore_index=True)
    
    # 保存合并详情
    final_df.to_csv(os.path.join(root, f"all_detailed_emr_results_{version}.csv"), index=False)

    # --- 全局 AUC 计算 (循环处理) ---
    print("\n📊 ===== Global AUC Summary =====")
    if {"label"}.issubset(final_df.columns):
        for metric, col in metric_config.items():
            if col in final_df.columns:
                score = roc_auc_score(final_df["label"], final_df[col])
                print(f"🌟 Overall {metric}: {score:.4f}")
    
    # 5. 保存分视频 AUC 结果
    auc_df = pd.DataFrame(auc_records)
    if not auc_df.empty:
        auc_df["timestamp"] = run_time
        # 自动排序列：vid_name + 指标列 + timestamp
        cols = ["vid_name"] + list(metric_config.keys()) + ["timestamp"]
        # 防止某些列计算失败导致不存在
        cols = [c for c in cols if c in auc_df.columns]
        
        save_path = os.path.join(root, f"per_video_auc_{version}.csv")
        auc_df[cols].to_csv(save_path, index=False)
        print(f"\n✅ Per-video AUC saved: {save_path}")

    return final_df, auc_df

def process_unknown(memory,method='freq'):
    # 1. 收集所有动作，并排除 unknown
    action_list = sorted({
        a for item in memory.values()
        for a in item['action']
        if a != 'unknown'
    })

    # 2. unknown → 替换成全集
    for item in memory.values():
        if 'unknown' in item['action']:
            if method == 'frequent':
                item['action'] = action_list.copy()
            elif method == 'all':
                item['action'] = ['skateboard', 'running', 'bicycle', 'car']
    return memory
