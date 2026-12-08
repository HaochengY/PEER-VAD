from paths import BASELINE_ROOT, DATA_ROOT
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
        # 0. Helper: extract the frame index
# For filenames such as "01_0025_150.jpg" or "150.jpg", use the last numeric component
def get_frame_idx(filename):
    try:
        base = os.path.splitext(os.path.basename(filename))[0]
        # Try the component after the last underscore; otherwise use the full filename stem
        parts = base.split('_')
        if len(parts) > 1 and parts[-1].isdigit():
            return int(parts[-1])
        elif base.isdigit():
            return int(base)
        # Adapt this fallback if your dataset uses a different filename format.
        # For the vid_frame.jpg format, use the last component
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
    """Return the path of the previous frame."""
    folder, name = os.path.split(img_path)
    stem, ext = os.path.splitext(name)
    prev = int(stem) - 1
    prev_path = os.path.join(folder, f"{prev:03d}{ext}")
    return prev_path if os.path.exists(prev_path) else None

def find_next_frame(img_path):
    """Return the path of the next frame."""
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
    Accept config as a dictionary.
    """
    logger = get_logger(vid_name)
    benchmark = config['benchmark']  # Updated to use dictionary access
    
    # 0. Path configuration
    # result_root is defined in CONFIG
    base_dir = os.path.join(config['result_root'], benchmark, vid_name, f"{benchmark}_{version}")
    os.makedirs(base_dir, exist_ok=True)
    
    # Ground-truth path
    df_path = os.path.join(config['df_dict_root'], f"{vid_name}.csv")

    # JSON path
    if not mode:
        json_path = os.path.join(base_dir, f"original_memory_{vid_name}_{benchmark}_{version}.json")
        out_csv_name = f"detailed_results_{version}.csv"
    else:
        json_path = os.path.join(base_dir, f"{mode}_memory_{vid_name}_{benchmark}_{version}.json")
        out_csv_name = f"detailed_{mode}_results_{version}.csv"

    out_txt_path = os.path.join(base_dir, f"metrics_{version}.txt")
    out_csv_path = os.path.join(base_dir, out_csv_name)

    try:
        # 1️⃣ Load the base DataFrame
        if not os.path.exists(df_path):
            logger.error(f"❌ DF path not found: {df_path}")
            return -1, -1, -1
            
        df = pd.read_csv(df_path)

        # 2️⃣ Get the baseline score (STG-NF)
        df["real_pred"] = pd.to_numeric(df["pred"], errors='coerce').fillna(0)
        
        # Check that config contains stgnf_path and that the file exists
        if benchmark == 'stgnf' and 'stgnf_path' in config and os.path.exists(config['stgnf_path']):
            try:
                # Keep the loading logic unchanged; only the path source has changed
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

        # 3️⃣ Get model output using a set and vectorized matching
        try:
            if os.path.exists(json_path):
                with open(json_path, 'r') as f:
                    res = json.load(f)
                
                anomaly_frames = set()
                for k, v in res.items():
                    if 'period' in v:
                        for p in v['period']:
                            anomaly_frames.add(f"{vid_name}_{os.path.basename(p)}")
                
                # Vectorized matching
                df_filenames = df['frame'].apply(os.path.basename)
                df["pred2"] = df_filenames.isin(anomaly_frames).astype(int)
            else:
                # logger.warning(f"⚠️ JSON not found: {json_path}")
                df["pred2"] = 0
        except Exception as e:
            logger.warning(f"⚠️ Failed to process JSON: {e}")
            df["pred2"] = 0

        # 4️⃣ Convert data types and compute final predictions
        df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0)
        df["real_pred"] = pd.to_numeric(df["real_pred"], errors="coerce").fillna(0)
        df["pred2"] = pd.to_numeric(df["pred2"], errors="coerce").fillna(0)

        # Ensure compute_final_value is defined
        df["final_pred"] = df.apply(lambda r: compute_final_value(r["pred2"], r["real_pred"]), axis=1)

        # 5️⃣ Smoothing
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

        # 7️⃣ Write the report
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

    folder = f"{DATA_ROOT}/shanghaitech/selfmodify/crop/{vid_name}/result"
    deleted = 0

    # =============================
    # 1) Delete all JPG files, including those in subdirectories
    # =============================
    for f in glob.glob(os.path.join(folder, "**/*.jpg"), recursive=True):
        os.remove(f)
        deleted += 1

    # =============================
    # 2) Remove empty directories, starting with the deepest ones
    # =============================
    removed_dirs = 0
    for root, dirs, files in os.walk(folder, topdown=False):
        # Skip the result root directory
        if root == folder:
            continue
        if not dirs and not files:  # Empty directory
            os.rmdir(root)
            removed_dirs += 1

    logger.info(
        f"[clean_result] Deleted {deleted} JPG files and removed {removed_dirs} empty subdirectories → {folder}"
    )


import matplotlib.pyplot as plt
from PIL import Image

def save_bbox_crop(img_path, bbox, label=None, save_path=None, expand_ratio=0.5):
    """
    Crop the image using bbox and save it to save_path.
    For the 'person' class, expand the bounding box to include more surrounding context.
    expand_ratio controls expansion on all four sides (default: 50%).
    """

    if bbox is None:
        print("❌ bbox is None; cannot crop the image.")
        return

    if save_path is None:
        raise ValueError("❌ Please provide save_path!")

    img = Image.open(img_path)
    W, H = img.size

    x1, y1, x2, y2 = map(int, bbox)

    if label == "person":
        # Expansion ratio
        w = x2 - x1
        h = y2 - y1

        dx = int(w * expand_ratio)
        dy = int(h * expand_ratio)

        # Expand the bounding box
        x1 -= dx
        x2 += dx
        y1 -= dy
        y2 += dy

        # Clamp the coordinates to the image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W - 1, x2)
        y2 = min(H - 1, y2)

    # Crop
    crop = img.crop((x1, y1, x2, y2))

    # Save
    crop.save(save_path)



def is_frame_revised_by_prefix(cur_action, prev_path, new_memory):
    """
    Check whether prev_path falls within the frame range of an already revised event with the same cur_action prefix.
    """

    # Current action prefix, e.g. skateboard_3 → skateboard
    prefix = cur_action.split("_")[0]

    # Extract the frame index from prev_path, e.g. xxx_023.jpg → 23
    try:
        prev_frame_id = int(os.path.basename(prev_path)[-7:-4])
    except:
        return False  # Treat the frame as unrevised if its index cannot be extracted

    # Iterate over events in new_memory with the same prefix
    for key, info in new_memory.items():
        if not key.startswith(prefix):
            continue

        period = info.get("period", [])
        if not period:
            continue

        # ===== Get the start and end frame indices for this event =====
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

        # ===== Check whether the current frame lies within the event interval =====
        if start_f <= prev_frame_id <= end_f:
            return True

    return False

def sort_key_event(item):
    """
    item: (key, value)
    key has the form running_3 or skateboard_10
    Return the sort key: (prefix, numeric index)
    """
    key = item[0]
    parts = key.split("_")

    prefix = parts[0]
    try:
        idx = int(parts[1])
    except:
        idx = 999999  # Fallback

    return (prefix, idx)





def send_email(content="Notification from PEER-VAD."):
    """Send an explicitly requested notification using environment credentials."""
    import smtplib
    from email.mime.text import MIMEText

    sender = os.environ.get("PEER_VAD_SMTP_USERNAME")
    password = os.environ.get("PEER_VAD_SMTP_PASSWORD")
    receiver = os.environ.get("PEER_VAD_SMTP_RECIPIENT") or sender
    if not sender or not password:
        raise RuntimeError(
            "Set PEER_VAD_SMTP_USERNAME and PEER_VAD_SMTP_PASSWORD before sending email."
        )
    host = os.environ.get("PEER_VAD_SMTP_HOST", "smtp.qq.com")
    port = int(os.environ.get("PEER_VAD_SMTP_PORT", "465"))
    msg = MIMEText(content, "plain", "utf-8")
    msg["Subject"] = "PEER-VAD execution alert"
    msg["From"] = sender
    msg["To"] = receiver
    try:
        with smtplib.SMTP_SSL(host, port, timeout=30) as server:
            server.login(sender, password)
            server.sendmail(sender, [receiver], msg.as_string())
        print("Email notification sent successfully.")
    except Exception as error:
        print(f"Email notification failed: {error}")


def compute_final_value(pred2, real_pred):
    """
    Excel-style logic:
    IF(pred2==1, 1,
        IF(real_pred<0.5, real_pred, 0)
    )
    """
    if pred2 == 1:
        return 1
    return real_pred if real_pred < 0.5 else 0



def process_unknown(memory,method='freq'):
    # 1. Collect all actions except unknown
    action_list = sorted({
        a for item in memory.values()
        for a in item['action']
        if a != 'unknown'
    })

    # 2. Replace unknown with the full action set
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
    Compute AUC after dropping NaNs while keeping labels and scores aligned.
    df: DataFrame
    label_col: Label column name
    score_col: Score column name
    pos_label: Positive class (default=1)
    """

    # Drop NaNs
    sub = df[[label_col, score_col]].dropna()

    if sub.empty:
        print(f"[WARN] No valid data in column {score_col}; returning NaN")
        return np.nan

    labels = sub[label_col].values
    scores = sub[score_col].values

    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        # AUC is undefined when labels contain only one class
        print(f"[WARN] Labels for {score_col} contain only one class; returning NaN")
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
    1. Core: use GT and Score from the STG-NF file as the source of truth.
    2. Ignore the label/gt columns in per-video CSV files.
    3. Automatically align lengths to handle mismatches.
    """
    
    # --- 1. Configuration and paths ---
    only_version = version.split("_")[-1]
    base_dir = f"{DATA_ROOT}/{dataset}/selfmodify/result"
    root = os.path.join(base_dir, benchmark)
    sota_path = f"{BASELINE_ROOT}/{dataset}/{dataset}_merged_sota.csv"
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"🔍 [Start] Scanning: {root} | Baseline:{benchmark}")

    # --- 2. Load the reference ground truth (master GT source) ---
    if not os.path.exists(sota_path):
        print(f"❌ Critical Error: sota file not found at {sota_path}")
        return None, None

    print("📖 Loading Master GT & Base Scores from sota_path...")
    master_df = pd.read_csv(sota_path)
    
    # Extract the folder name (assuming frame uses the "folder/img_xxx.jpg" format)
    master_df['folder'] = master_df['frame'].apply(lambda x: x[:7])
    
    # Check the original STG-NF AUC for debugging
    name_map = {"ar": "AR",
                'stgnf':'stg_nf',
                'LGN-Netf':'LGN-Netf',
                "MLEP":"MLEP"}
    if benchmark not in name_map:
        name_map[benchmark] = benchmark
    if 'label' in master_df.columns and name_map[benchmark] in master_df.columns:
        raw_global_auc = safe_auc(master_df, "label", name_map[benchmark])
        print(f"🌟 [DEBUG] {benchmark} Original Global AUC: {raw_global_auc:.5f}")
    
    # Map reference data as folder -> DataFrame, sorted by frame
    # Keep only the required columns: gt (label), score (original score), and frame (alignment)
    gt_map = {
        folder: grp.sort_values("frame").reset_index(drop=True)[["label", name_map[benchmark]]] 
        for folder, grp in master_df.groupby("folder")
    }

    # --- 3. Prepare containers and configuration ---
    all_dfs = []
    auc_records = []
    
    # Define the column-name mapping
    metric_config = {
        "auc_base": "base_score",
        "auc_pred_smooth": "pred_smooth",
        "auc_final_smooth": "final_smooth"
    }

    # --- 4. Process each video ---
    for folder in sorted(os.listdir(root)):
        pred_csv_path = os.path.join(root, folder, version, f"detailed_emr_new_2_results_{only_version}.csv")
        
        # Skip missing files and folders absent from the reference data
        if not os.path.isfile(pred_csv_path): 
            continue
        if folder not in gt_map:
            print(f"⚠️ Skipping {folder}: Not found in STG-NF master file.")
            continue

        try:
            # A. Load the current predictions
            cur_df = pd.read_csv(pred_csv_path)
            
            # B. Get the reference data (master data)
            ref_df = gt_map[folder].copy() # Copy to avoid modifying the original dictionary
            
            # C. Length alignment (critical)
            len_ref = len(ref_df)
            len_cur = len(cur_df)
            
            # Extract pred2 (adjust this if the column uses a different name)
            if "pred2" in cur_df.columns:
                new_pred_col = cur_df["pred2"].astype(float)
            else:
                new_pred_col = cur_df["pred"].astype(float) # Fallback

            # Handle length mismatches (usually one frame)
            if len_cur == len_ref:
                ref_df["new_pred"] = new_pred_col
            elif len_cur == len_ref + 1:
                # If one prediction frame is missing, prepend zero or repeat the first frame
                padded = pd.concat([pd.Series([new_pred_col.iloc[0]]), new_pred_col], ignore_index=True)
                ref_df["new_pred"] = padded
            elif len_cur > len_ref:
                 # Truncate excess prediction frames
                ref_df["new_pred"] = new_pred_col.iloc[:len_ref].values
            else:
                print(f"❌ Length mismatch too large {folder}: Ref={len_ref}, Pred={len_cur}")
                continue
            ref_df["frame"] = cur_df['frame']

            # Rename the reference score column for subsequent processing
            ref_df.rename(columns={name_map[benchmark]: "base_score"}, inplace=True)

            # D. Compute fused scores
            # Assume compute_final_value is a global function
            ref_df["final_score"] = ref_df.apply(
                lambda r: compute_final_value(r["new_pred"], r["base_score"]), axis=1
            )

            # E. Apply smoothing in batch
            smooth_cols_map = {
                "new_pred": "pred_smooth",
                "final_score": "final_smooth"
            }
            # if smooth_base:
            #     smooth_cols_map["base_score"] = "base_score_smooth"

            for raw, smoothed in smooth_cols_map.items():
                ref_df[smoothed] = ref_df[raw].ewm(span=10, adjust=True).mean()

            # Record vid_name
            ref_df["vid_name"] = folder
            
            # Keep the processed DataFrame containing GT, Base, Pred, and Final
            all_dfs.append(ref_df)

            # F. Compute per-video AUC using only the master ground truth
            # Compute AUC only when GT contains both 0 and 1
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

    # --- 5. Aggregate results and compute global metrics ---
    if not all_dfs:
        print("⚠️ No valid data processed.")
        return None, None

    # Concatenate data from all videos
    final_df = pd.concat(all_dfs, ignore_index=True)
    
    # Save the complete detailed table
    save_detail_path = os.path.join(root, f"all_detailed_emr_results_{version}.csv")
    if benchmark == 'Jigsaw' and dataset == 'shanghaitech':
        videos_to_exclude = ['12_0173', '12_0174', '12_0175']
        final_df = final_df[~final_df['vid_name'].isin(videos_to_exclude)]
    final_df.to_csv(save_detail_path, index=False)
    print(f"\n💾 Saved detailed results to: {save_detail_path}")

    # Compute global AUC
    print(f"\n📊 ====={version} Global AUC Summary  =====")
    if "label" in final_df.columns:
        for metric_name, score_col in metric_config.items():
            if score_col in final_df.columns:
                g_auc = safe_auc(final_df, "label", score_col)

                print(f"🌟 Global {metric_name}: {g_auc:.5f}")
    
    # Save per-video AUC
    if auc_records:
        auc_df = pd.DataFrame(auc_records)
        auc_df["timestamp"] = run_time
        
        # Arrange the column order
        cols = ["vid_name"] + list(metric_config.keys()) + ["timestamp"]
        cols = [c for c in cols if c in auc_df.columns]
        
        save_auc_path = os.path.join(root, f"per_video_auc_{version}.csv")
        auc_df[cols].to_csv(save_auc_path, index=False)
        print(f"✅ Saved per-video AUC to: {save_auc_path}")
        return final_df, auc_df
    
    return final_df, None
