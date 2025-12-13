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
import re
        # 0. 辅助函数：提取帧号
# 假设文件名格式为 "01_0025_150.jpg" 或 "150.jpg"，取最后一个数字部分
def get_frame_idx(filename):
    try:
        base = os.path.splitext(os.path.basename(filename))[0]
        # 尝试取最后一个下划线后的部分，如果失败则取整个文件名
        parts = base.split('_')
        if len(parts) > 1 and parts[-1].isdigit():
            return int(parts[-1])
        elif base.isdigit():
            return int(base)
        # 针对你的特定数据格式，可能需要调整这里。
        # 假设你的格式是 vid_frame.jpg，取最后一段
        return int(re.findall(r'\d+', base)[-1]) 
    except:
        return -1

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


def evaluate_video(config, vid_name, duration, STATS, version, mode=None):
    """
    适配字典类型的 config
    """
    logger = get_logger(vid_name)
    benchmark = config['benchmark']  # 修改点：字典访问
    
    # 0. 路径配置
    # result_root 在 CONFIG 中定义
    base_dir = os.path.join(config['result_root'], benchmark, vid_name, f"{benchmark}_{version}")
    os.makedirs(base_dir, exist_ok=True)
    
    # GT 路径
    df_path = os.path.join(config['df_dict_root'], f"{vid_name}.csv")

    # JSON 路径
    if not mode:
        json_path = os.path.join(base_dir, f"original_memory_{vid_name}_{benchmark}_{version}.json")
        out_csv_name = f"detailed_results_{version}.csv"
    else:
        json_path = os.path.join(base_dir, f"{mode}_memory_{vid_name}_{benchmark}_{version}.json")
        out_csv_name = f"detailed_{mode}_results_{version}.csv"

    out_txt_path = os.path.join(base_dir, f"metrics_{version}.txt")
    out_csv_path = os.path.join(base_dir, out_csv_name)

    try:
        # 1️⃣ 读取基础 Dataframe
        if not os.path.exists(df_path):
            logger.error(f"❌ DF path not found: {df_path}")
            return -1, -1, -1
            
        df = pd.read_csv(df_path)

        # 2️⃣ 获取 Baseline Score (STG-NF)
        df["real_pred"] = pd.to_numeric(df["pred"], errors='coerce').fillna(0)
        
        # 检查 stgnf_path 是否在 config 中且存在
        if benchmark == 'stgnf' and 'stgnf_path' in config and os.path.exists(config['stgnf_path']):
            try:
                # 这里的读取逻辑保持不变，只是路径来源变了
                stg_full = pd.read_csv(config['stgnf_path'])
                matched_stg = stg_full[stg_full["frame"].str.contains(f"{vid_name}", regex=False)].copy()
                
                if not matched_stg.empty:
                    matched_stg = matched_stg.sort_values("frame").reset_index(drop=True)
                    if len(matched_stg) == len(df):
                        df["real_pred"] = matched_stg["norm_score"].values
                    elif len(matched_stg) == len(df) - 1:
                        padded = np.concatenate(([0.0], matched_stg["norm_score"].values))
                        df["real_pred"] = padded
            except Exception as e:
                logger.warning(f"⚠️ Failed to load STG-NF scores: {e}")

        # 3️⃣ 获取 Model Output (Set + Vectorization)
        try:
            if os.path.exists(json_path):
                with open(json_path, 'r') as f:
                    res = json.load(f)
                
                anomaly_frames = set()
                for k, v in res.items():
                    if 'period' in v:
                        for p in v['period']:
                            anomaly_frames.add(f"{vid_name}_{os.path.basename(p)}")
                
                # 向量化匹配
                df_filenames = df['frame'].apply(os.path.basename)
                df["pred2"] = df_filenames.isin(anomaly_frames).astype(int)
            else:
                # logger.warning(f"⚠️ JSON not found: {json_path}")
                df["pred2"] = 0
        except Exception as e:
            logger.warning(f"⚠️ Failed to process JSON: {e}")
            df["pred2"] = 0

        # 4️⃣ 类型转换与 Final 计算
        df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0)
        df["real_pred"] = pd.to_numeric(df["real_pred"], errors="coerce").fillna(0)
        df["pred2"] = pd.to_numeric(df["pred2"], errors="coerce").fillna(0)

        # 确保 compute_final_value 存在
        df["final_pred"] = df.apply(lambda r: compute_final_value(r["pred2"], r["real_pred"]), axis=1)

        # 5️⃣ 平滑
        for col in ["real_pred", "pred2", "final_pred"]:
            df[f"{col}_smooth"] = df[col].ewm(span=10, adjust=True).mean()

        # 6️⃣ AUC
        auc_results = {"Base": 0.0, "Model": 0.0, "Final": 0.0}
        if len(df["label"].unique()) >= 2:
            try:
                auc_results["Base"] = roc_auc_score(df["label"], df["real_pred_smooth"])
                auc_results["Model"] = roc_auc_score(df["label"], df["pred2_smooth"])
                auc_results["Final"] = roc_auc_score(df["label"], df["final_pred_smooth"])
            except:
                pass

        auc_base, auc_model, auc_final = auc_results["Base"], auc_results["Model"], auc_results["Final"]

        # 7️⃣ 写报告
        with open(out_txt_path, "w") as f:
            f.write(f"📊 Evaluation for {vid_name} ({benchmark})\n")
            f.write(f"🕒 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"⏱️ Duration: {duration}\n")
            f.write(f"🏆 AUC Scores (Smoothed):\n")
            f.write(f"  🔹 Base: {auc_base:.4f}\n")
            f.write(f"  🔸 Model: {auc_model:.4f}\n")
            f.write(f"  🚀 Final: {auc_final:.4f}\n")
            
        df.to_csv(out_csv_path, index=False)
        logger.info(f"✅ {vid_name} Done! Base={auc_base:.4f} | Original={auc_model:.4f} | Smoothed={auc_final:.4f}")
        
        return auc_base, auc_model, auc_final

    except Exception as e:
        logger.error(f"❌ Error in {vid_name}: {e}", exc_info=True)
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
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd

def safe_auc(df, label_col, score_col, pos_label=1):
    """
    计算 AUC，自动过滤 NaN，并保证 label 与 score 对齐。
    df: DataFrame
    label_col: 标签列名
    score_col: 分数列名
    pos_label: 正类（默认=1）
    """

    # 过滤掉 NaN
    sub = df[[label_col, score_col]].dropna()

    if sub.empty:
        print(f"[WARN] {score_col} 列无有效数据！返回 NaN")
        return np.nan

    labels = sub[label_col].values
    scores = sub[score_col].values

    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        # 当 label 只有一种类别时会报错
        print(f"[WARN] {score_col} 的标签不够（只包含一种类别），返回 NaN")
        return np.nan

    return auc


import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import roc_auc_score

def evaluate_vad_results(dataset, benchmark, version="v13"):
    """
    Refactored Logic V2:
    1. 【核心】强制使用 STG-NF 文件的 GT 和 Score 作为标准 (Source of Truth)。
    2. 忽略子文件夹 CSV 中的 label/gt 列。
    3. 自动对齐长度 (Handle length mismatch)。
    """
    
    # --- 1. 配置与路径 ---
    only_version = version.split("_")[-1]
    base_dir = f"/data1/yhc/dataset/{dataset}/selfmodify/result"
    root = os.path.join(base_dir, benchmark)
    sota_path = f"/data0/data/yhc/SOTAs/{dataset}/{dataset}_merged_sota.csv"
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"🔍 [Start] Scanning: {root} | Baseline:{benchmark}")

    # --- 2. 加载标准答案 (Master GT Source) ---
    if not os.path.exists(sota_path):
        print(f"❌ Critical Error: sota file not found at {sota_path}")
        return None, None

    print("📖 Loading Master GT & Base Scores from sota_path...")
    master_df = pd.read_csv(sota_path)
    
    # 提取 folder 名 (假设 frame 格式为 "folder/img_xxx.jpg")
    master_df['folder'] = master_df['frame'].apply(lambda x: x[:7])
    
    # 检查原始 STG-NF 的 AUC (Debug 用)
    name_map = {"ar": "AR",
                'stgnf':'stg_nf',
                'LGN-Netf':'LGN-Netf',
                "MLEP":"MLEP"}
    if benchmark not in name_map:
        name_map[benchmark] = benchmark
    if 'label' in master_df.columns and name_map[benchmark] in master_df.columns:
        raw_global_auc = safe_auc(master_df, "label", name_map[benchmark])
        print(f"🌟 [DEBUG] {benchmark} Original Global AUC: {raw_global_auc:.5f}")
    
    # 将标准数据转为字典映射: folder -> DataFrame (按帧排序)
    # 只保留需要的列：gt (标签), score (原始分), frame (用于对齐)
    gt_map = {
        folder: grp.sort_values("frame").reset_index(drop=True)[["label", name_map[benchmark]]] 
        for folder, grp in master_df.groupby("folder")
    }

    # --- 3. 准备容器与配置 ---
    all_dfs = []
    auc_records = []
    
    # 定义列名映射
    metric_config = {
        "auc_base": "base_score",
        "auc_pred_smooth": "pred_smooth",
        "auc_final_smooth": "final_smooth"
    }

    # --- 4. 循环处理视频 ---
    for folder in sorted(os.listdir(root)):
        pred_csv_path = os.path.join(root, folder, version, f"detailed_emr_new_2_results_{only_version}.csv")
        
        # 跳过文件不存在或不在标准库中的文件夹
        if not os.path.isfile(pred_csv_path): 
            continue
        if folder not in gt_map:
            print(f"⚠️ Skipping {folder}: Not found in STG-NF master file.")
            continue

        try:
            # A. 加载当前预测结果
            cur_df = pd.read_csv(pred_csv_path)
            
            # B. 获取标准答案 (Master Data)
            ref_df = gt_map[folder].copy() # 必须 copy，防止修改原字典
            
            # C. 长度对齐逻辑 (Critical Alignment)
            len_ref = len(ref_df)
            len_cur = len(cur_df)
            
            # 提取 pred2 (如果不叫 pred2 请修改此处)
            if "pred2" in cur_df.columns:
                new_pred_col = cur_df["pred2"].astype(float)
            else:
                new_pred_col = cur_df["pred"].astype(float) # Fallback

            # 处理长度不一致 (通常差1帧)
            if len_cur == len_ref:
                ref_df["new_pred"] = new_pred_col
            elif len_cur == len_ref + 1:
                # 预测少1帧，前面补0或复制第一帧
                padded = pd.concat([pd.Series([new_pred_col.iloc[0]]), new_pred_col], ignore_index=True)
                ref_df["new_pred"] = padded
            elif len_cur > len_ref:
                 # 预测多，截断
                ref_df["new_pred"] = new_pred_col.iloc[:len_ref].values
            else:
                print(f"❌ Length mismatch too large {folder}: Ref={len_ref}, Pred={len_cur}")
                continue
            ref_df["frame"] = cur_df['frame']

            # 重命名标准分，方便后续处理
            ref_df.rename(columns={name_map[benchmark]: "base_score"}, inplace=True)

            # D. 计算融合分 (Fusion)
            # 假设 compute_final_value 是全局函数
            ref_df["final_score"] = ref_df.apply(
                lambda r: compute_final_value(r["new_pred"], r["base_score"]), axis=1
            )

            # E. 批量平滑 (Smoothing)
            smooth_cols_map = {
                "new_pred": "pred_smooth",
                "final_score": "final_smooth"
            }
            # if smooth_base:
            #     smooth_cols_map["base_score"] = "base_score_smooth"

            for raw, smoothed in smooth_cols_map.items():
                ref_df[smoothed] = ref_df[raw].ewm(span=10, adjust=True).mean()

            # 记录 vid_name
            ref_df["vid_name"] = folder
            
            # 保存处理后的 DF (包含 GT, Base, Pred, Final)
            all_dfs.append(ref_df)

            # F. 计算单视频 AUC (只用 master gt)
            # 只有当 GT 包含 0 和 1 时才计算 AUC
            if len(ref_df["label"].unique()) > 1:
                record = {"vid_name": folder}
                for metric_name, score_col in metric_config.items():
                    if score_col in ref_df.columns:
                        auc_val = safe_auc(ref_df, "label", score_col)

                        record[metric_name] = auc_val
                    else:
                        record[metric_name] = 0.0
                
                print(f"🎯 {folder}: Base={record['auc_base']:.4f} | Final={record['auc_final_smooth']:.4f}")
                auc_records.append(record)
            else:
                print(f"⚠️ {folder}: GT only has one class (skip AUC)")

        except Exception as e:
            print(f"❌ Error processing {folder}: {e}")
            import traceback
            traceback.print_exc()

    # --- 5. 汇总与全局计算 ---
    if not all_dfs:
        print("⚠️ No valid data processed.")
        return None, None

    # 合并所有视频的数据
    final_df = pd.concat(all_dfs, ignore_index=True)
    
    # 保存详细大表
    save_detail_path = os.path.join(root, f"all_detailed_emr_results_{version}.csv")
    if benchmark == 'Jigsaw' and dataset == 'shanghaitech':
        videos_to_exclude = ['12_0173', '12_0174', '12_0175']
        final_df = final_df[~final_df['vid_name'].isin(videos_to_exclude)]
    final_df.to_csv(save_detail_path, index=False)
    print(f"\n💾 Saved detailed results to: {save_detail_path}")

    # 计算全局 AUC
    print(f"\n📊 ====={version} Global AUC Summary  =====")
    if "label" in final_df.columns:
        for metric_name, score_col in metric_config.items():
            if score_col in final_df.columns:
                g_auc = safe_auc(final_df, "label", score_col)

                print(f"🌟 Global {metric_name}: {g_auc:.5f}")
    
    # 保存分视频 AUC
    if auc_records:
        auc_df = pd.DataFrame(auc_records)
        auc_df["timestamp"] = run_time
        
        # 整理列顺序
        cols = ["vid_name"] + list(metric_config.keys()) + ["timestamp"]
        cols = [c for c in cols if c in auc_df.columns]
        
        save_auc_path = os.path.join(root, f"per_video_auc_{version}.csv")
        auc_df[cols].to_csv(save_auc_path, index=False)
        print(f"✅ Saved per-video AUC to: {save_auc_path}")
        return final_df, auc_df
    
    return final_df, None