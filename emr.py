from paths import DATA_ROOT, WORK_ROOT
import os
import re
import json
import numpy as np
from PIL import Image
import torch
import clip
import matplotlib.pyplot as plt
from logger import get_logger


# ==============================================================
# 1. Utility: parse frame numbers.
# ==============================================================
def get_frame_num_from_filename(name):
    """Extract the leading numeric frame ID from xxx.jpg or xxx_2.jpg."""
    name = os.path.splitext(os.path.basename(name))[0]
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else None


# ==============================================================
# 2. Collect all evidence in the start-end range from the key directory.
# ==============================================================
def collect_evidence_images(folder, start_frame, end_frame):
    if not os.path.exists(folder):
        return []

    imgs = []
    for f in os.listdir(folder):
        if f.lower().endswith(".jpg"):
            n = get_frame_num_from_filename(f)
            if n is not None and start_frame <= n <= end_frame:
                imgs.append(os.path.join(folder, f))
    return sorted(imgs)


# ==============================================================
# 3. Convert a period to start/end frames.
# ==============================================================
def get_period_range(period_list):
    nums = [
        int(os.path.splitext(os.path.basename(p))[0]) for p in period_list
    ]
    return min(nums), max(nums)


# ==============================================================
# 4. Collect evidence from the entire memory.
# ==============================================================
def collect_all_res_evidence(res, base_folder):
    evidence_map = {}

    for key, v in res.items():
        period = v.get("period", [])
        if not period:
            continue

        start_f, end_f = get_period_range(period)
        folder = os.path.join(base_folder, key)

        evidence_map[key] = collect_evidence_images(folder, start_f, end_f)

    return evidence_map


# ==============================================================
# 5. Load CLIP.
# ==============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess = clip.load("ViT-B/32", device=device)


def extract_clip_feat(img_path):
    try:
        img = Image.open(img_path).convert("RGB")
        img = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = clip_model.encode_image(img)
        return feat.cpu().numpy()[0]
    except:
        return None


# ==============================================================
# 6. Compute the average CLIP feature for each event.
# ==============================================================
def compute_avg_clip_features(evidence_map):
    feat_dict = {}

    for key, imgs in evidence_map.items():
        feats = []
        for p in imgs:
            f = extract_clip_feat(p)
            if f is not None:
                feats.append(f)
        if feats:
            feat_dict[key] = np.mean(np.stack(feats), axis=0)

    return feat_dict


# ==============================================================
# 7. Compute the visual similarity matrix.
# ==============================================================
def compute_similarity_matrix(feat_dict):
    keys = list(feat_dict.keys())
    N = len(keys)
    sim_m = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            f1, f2 = feat_dict[keys[i]], feat_dict[keys[j]]
            sim = np.dot(f1, f2) / (np.linalg.norm(f1)*np.linalg.norm(f2)+1e-8)
            sim_m[i, j] = sim

    return keys, sim_m


# ==============================================================
# 8. center frame
# ==============================================================
def get_center_frame(period):
    nums = sorted([
        int(os.path.splitext(os.path.basename(p))[0]) for p in period
    ])
    return nums[len(nums)//2]


# ==============================================================
# 9. event length
# ==============================================================
def get_event_length(period):
    nums = sorted([
        int(os.path.splitext(os.path.basename(p))[0]) for p in period
    ])
    return nums[-1] - nums[0] + 1


# ==============================================================
# 10. Visual similarity x decay x length boost.
# ==============================================================
def fuse_similarity(sim_matrix, keys, period_map, sigma=50):
    """
    sim_matrix: CLIP visual similarity matrix (NxN).
    keys: Key order corresponding to sim_matrix.
    period_map: {key: period_list}, where period_list is the period from raw memory.
    sigma: Controls the strength of temporal decay.

    Returns:
        sim_new: Matrix combining temporal and visual similarity.
        decay: Boundary decay matrix.
    """

    # =====================================================
    # 1. Parse the start and end frames of each event.
    # =====================================================
    info = {}
    for k in keys:
        nums = sorted([
            int(os.path.splitext(os.path.basename(p))[0])
            for p in period_map[k]['period']
        ])
        s, e = nums[0], nums[-1]
        info[k] = (s, e)   # (start, end)
    
    N = len(keys)
    decay = np.zeros((N, N))
    sim_new = np.zeros((N, N))

    # =====================================================
    # 2. Compute boundary-distance decay.
    # =====================================================
    # Compute the Manhattan distance between boundaries.
    for i in range(N):
        s1, e1 = info[keys[i]]
        for j in range(N):
            s2, e2 = info[keys[j]]

            # Minimum distance between segments (positive if separated; zero if overlapping/adjacent).
            if e1 < s2:
                d = s2 - e1
            elif e2 < s1:
                d = s1 - e2
            else:
                d = 0

            # Penalty function: penalize large distances without boosting similarity.
            decay[i, j] = np.exp(-(d ** 2) / (2 * sigma ** 2))

    sim_new = sim_matrix * decay
    return sim_new, decay

import json
import os

def build_json_outputs(events, single_periods, global_period, vid_name):
    """
    Input:
        events          —— List of event names, for example ['skateboard_10', 'skateboard_11', ...]
        single_periods  —— Frame list for each individual event.
        global_period   —— (global start frame, global end frame).
        vid_name        —— '01_0015'

    Output:
        json_all  —— Separate output for each event.
        json_real —— Overall anomaly span.
    """

    # Used as the path prefix.
    frame_base = f"{DATA_ROOT}/shanghaitech/testing/frames/{vid_name}"

    # =====================================================
    # 1. json_all (a separate period for each event).
    # =====================================================
    json_all = {}

    for evt in events:
        frames = single_periods[evt]
        json_all[evt] = {
            "period": [
                f"{frame_base}/{f:03d}.jpg"  # Zero-pad to three digits.
                for f in frames
            ]
        }

    # =====================================================
    # 2. json_real (one combined period).
    # =====================================================
    start_f, end_f = global_period

    # json_real = {
    #     prefix(event): {     # This can be changed to prefix(event).
    #         "period": [
    #             f"{frame_base}/{f:03d}.jpg"
    #             for f in range(start_f, end_f + 1)
    #         ]
    #     }
    # }
    json_real = None
    return json_all, json_real



def summarize_events(events, res):
    """
    Input: events = ["skateboard_10", "skateboard_11", ...]
    Output:events, single_periods, global_period
    """
    single_periods = {}
    all_frames = []

    for key in events:
        frame_list = []
        for path in res[key]["period"]:
            f = int(os.path.splitext(os.path.basename(path))[0])
            frame_list.append(f)

        frame_list = sorted(frame_list)
        single_periods[key] = frame_list
        all_frames.extend(frame_list)

    global_period = (min(all_frames), max(all_frames))

    return events, single_periods, global_period

import numpy as np

def merge_events_strict(vid_name, keys, sim_new, threshold, safeguard=0.8, group_by_prefix=True):
    """
    Input:
        threshold : Main threshold determining whether two events are eligible to merge.
        safeguard : Fallback threshold (safeguard).
                    Prevents incorrect A-B-C chain merging.
                    Before merging clusters X and Y, check the similarity of every node pair across the two clusters.
                    Allow merging only if even the least similar pair has similarity > safeguard.
                    Use a value below threshold (for example threshold=0.75, safeguard=0.5).
    """
    
    # Assume a get_logger function is available.
    # logger = get_logger(vid_name) 
    # Use print here for demonstration; replace it with a logger as needed.
    def log(msg):
        print(msg)

    log("================= 🔍 Original event list =================")
    log(keys)

    # 1. Grouping logic (unchanged).
    if group_by_prefix:
        groups = {}
        for k in keys:
            pref = k.split("_")[0]
            groups.setdefault(pref, []).append(k)
    else:
        groups = {"ALL": list(keys)}

    clusters_all = []

    # 2. Process each group.
    for pref, evts in groups.items():
        log(f"\n================= 🔧 Processing group: {pref} =================")
        
        n_evts = len(evts)
        if n_evts == 0:
            continue
        if n_evts == 1:
            clusters_all.append(evts)
            continue

        # Map keys to global indices for lookup in sim_new.
        key_to_global_idx = {k: keys.index(k) for k in evts}
        
        # --- Extract and sort edges instead of applying DFS directly to an undirected graph ---
        
        # 2.1 Collect all candidate edges (sim >= threshold).
        edges = []
        for i in range(n_evts):
            for j in range(i + 1, n_evts):
                k1, k2 = evts[i], evts[j]
                idx1, idx2 = key_to_global_idx[k1], key_to_global_idx[k2]
                sim = sim_new[idx1, idx2]
                
                if sim >= threshold:
                    edges.append({
                        'k1': k1, 'k2': k2, 
                        'idx1': idx1, 'idx2': idx2,
                        'sim': sim
                    })
        
        # 2.2 Sort by descending similarity (greedily merge the most similar first).
        edges.sort(key=lambda x: x['sim'], reverse=True)
        log(f"  Selected {len(edges)} candidate edges (sim >= {threshold}), sorted in descending order")

        # 2.3 Initialize clusters: each event starts in its own cluster.
        # Structure: clusters_map = { 'event_key': set(['event_key', ...]) }
        # Each key points to the set object for its cluster.
        current_clusters = {} 
        for k in evts:
            current_clusters[k] = {k} # The initial set contains only the event itself.

        # 2.4 Iterate over edges and try merging.
        for edge in edges:
            k1, k2 = edge['k1'], edge['k2']
            
            set1 = current_clusters[k1]
            set2 = current_clusters[k2]

            # Skip events already in the same cluster.
            if set1 is set2:
                continue

            # === 🛡️ Safeguard mechanism ===
            # Before merging set1 and set2, verify that the clusters are compatible.
            # Strategy: a variant of complete linkage.
            # Check the similarity of every pair across set1 and set2.
            # Reject the merge if any pair is below safeguard (alternatively, compute an average).
            
            can_merge = True
            min_pair_sim = 1.0
            
            for m1 in set1:
                for m2 in set2:
                    # Look up the global matrix.
                    i1 = key_to_global_idx[m1]
                    i2 = key_to_global_idx[m2]
                    s = sim_new[i1, i2]
                    
                    if s < min_pair_sim:
                        min_pair_sim = s
                    
                    # Stop immediately if any pair is too dissimilar to permit the merge.
                    if s < safeguard:
                        can_merge = False
                        log(f"    🚫 Rejected merge of [{k1}...] and [{k2}...]: similarity between {m1} and {m2} is only {s:.4f} (< {safeguard})")
                        break
                if not can_merge:
                    break
            
            if can_merge:
                # Perform the merge.
                log(f"    ✔ Merge: {list(set1)} + {list(set2)} (edge: {k1}-{k2}={edge['sim']:.4f}, minimum cross-cluster similarity={min_pair_sim:.4f})")
                
                # Add all elements of set2 to set1.
                set1.update(set2)
                
                # Update pointers so all elements of set2 point to set1.
                for node in set2:
                    current_clusters[node] = set1
            else:
                # Even if k1 and k2 are similar, reject the merge if their clusters are incompatible.
                pass

        # 2.5 Extract the final clusters and remove duplicates.
        unique_sets = []
        seen_ids = set()
        for k in evts:
            cluster_obj = current_clusters[k]
            if id(cluster_obj) not in seen_ids:
                unique_sets.append(sorted(list(cluster_obj)))
                seen_ids.add(id(cluster_obj))
        
        clusters_all.extend(unique_sets)
        for c in unique_sets:
            log(f"  → Resulting cluster: {c}")

    log("\n================= 🎉 Final event clusters =================")
    log(clusters_all)

    return clusters_all

import os
from collections import defaultdict

def build_merged_event_json(clusters, res):
    """
    Build merged-result JSON from the event clusters.

    New rule:
        majority_class = The class with the largest summed period length within the cluster.

    Args:
        clusters: List[List[str]]
        res: Original memory JSON; each event contains { "period": [...] }.
    """

    merged_json = {}
    merged_id = 1

    for cluster in clusters:

        # ======================================
        # 1️⃣ Sum the period frame counts for each prefix.
        # ======================================
        duration_sum = defaultdict(int)

        for event in cluster:
            prefix = event.split("_")[0]
            period_list = res[event]["period"]
            duration_sum[prefix] += len(period_list)

        # Choose the class with the largest total period as the majority class.
        majority_class = max(duration_sum.items(), key=lambda x: x[1])[0]

        # ======================================
        # 2️⃣ Collect every frame in the cluster.
        # ======================================
        all_frames = []
        for event in cluster:
            for p in res[event]["period"]:
                fnum = int(os.path.splitext(os.path.basename(p))[0])
                all_frames.append(fnum)

        if not all_frames:
            continue

        s, e = min(all_frames), max(all_frames)
        merged_frames = list(range(s, e + 1))

        # ======================================
        # 3️⃣ Build the merged period paths.
        # ======================================
        sample_path = res[cluster[0]]["period"][0]
        prefix_dir = os.path.dirname(sample_path)

        merged_paths = [
            os.path.join(prefix_dir, f"{str(i).zfill(3)}.jpg")
            for i in merged_frames
        ]

        # ======================================
        # 4️⃣ Write the new JSON.
        # ======================================
        new_key = f"{majority_class}_merged_{merged_id}"

        merged_json[new_key] = {
            "period": merged_paths,
            "source_events": cluster,
            "duration_sum": dict(duration_sum),
            "majority_class": majority_class
        }

        merged_id += 1

    return merged_json

def filter_clusters_by_length_and_dominant_prefix(clusters, merged_json):
    """
    clusters: List of event clusters (for example [['skateboard_2','skateboard_3'], ['running_1'], ...]).
    merged_json: Output from build_merged_event_json().

    Returns:
        filtered_clusters —— Filtered event clusters.
    """

    # ========= 1) Remove events of length <= 3 =========
    valid_clusters = []
    for cluster in clusters:
        # Find the corresponding merged event in merged_json.
        # A merged_json key has the form skateboard_merged_1.
        prefix = cluster[0].split("_")[0]

        # Find the matching merged_x for this prefix.
        merged_keys = [k for k in merged_json if k.startswith(prefix)]

        if not merged_keys:
            continue

        # Assume one merged_x per prefix and use the first match.
        merged_key = merged_keys[0]
        period = merged_json[merged_key]["period"]

        if len(period) > 3:
            valid_clusters.append(cluster)
        # Otherwise discard it because its duration is too short.

    if not valid_clusters:
        return []

    # ========= 2) Count occurrences of each prefix =========
    prefix_count = {}
    for cluster in valid_clusters:
        pref = cluster[0].split("_")[0]
        prefix_count[pref] = prefix_count.get(pref, 0) + 1

    # Find the most frequent prefix (anomalous action).
    dominant_prefix = max(prefix_count, key=prefix_count.get)

    # ========= 3) Keep only clusters matching dominant_prefix =========
    filtered = [
        c for c in valid_clusters
        if c[0].split("_")[0] == dominant_prefix
    ]

    return filtered

import os
import shutil

def rewrite_res_vehicle(res, vidname):
    """
    1. Rename the res keys:
          car_x, cart_x, motorcycle_x
       to vehicle_1, vehicle_2, ...
    2. Rename the directories accordingly:
       /crop/{vidname}/result/{old_key} → /crop/{vidname}/result/{new_key}

    Return new_res without modifying the original res.
    """

    base_dir = f"{WORK_ROOT}/GroundingDINOresult/crop/{vidname}/result"
    VEHICLE_SET = {"car", "cart", "motorcycle"}

    new_res = {}
    vehicle_counter = 1
    rename_map = {}    # old → new

    # ==== Step 1: Rename according to the res keys ====
    for old_key, value in res.items():
        prefix = old_key.split("_")[0]

        if prefix in VEHICLE_SET:
            new_key = f"vehicle_{vehicle_counter}"
            vehicle_counter += 1
        else:
            new_key = old_key

        new_res[new_key] = value
        rename_map[old_key] = new_key

    # ==== Step 2: Rename the corresponding directories ====
    for old_key, new_key in rename_map.items():

        if old_key == new_key:
            continue  # Skip directories that do not need renaming.

        old_folder = os.path.join(base_dir, old_key)
        new_folder = os.path.join(base_dir, new_key)

        if os.path.isdir(old_folder):
            # If new_folder exists, remove or merge it first; here, remove the existing destination to avoid conflicts.
            if os.path.exists(new_folder):
                shutil.rmtree(new_folder)

            shutil.move(old_folder, new_folder)
            print(f"📁 Rename folder: {old_key} → {new_key}")
        else:
            print(f"⚠️ Folder not found (skip): {old_folder}")

    print(f"✅ rewrite_res_vehicle({vidname}) completed with {vehicle_counter-1} vehicle events")

    return new_res



def clean_merged_events(merged_json, vid_name=None, clean_len=3):
    """
    Input:
        merged_json : { event_key : {"period": [...] } }
    
    Returns:
        cleaned_json: Filtered JSON.
    """

    # Optional logger.
    logger = None
    if vid_name is not None:
        logger = get_logger(vid_name)

    def log(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    log("============== 🧹 Start event filtering ==============")
    log(f"Input event count: {len(merged_json)}")

    # ============================================================
    # 1. Remove events whose period has at most 3 frames.
    # ============================================================
    short_events = []
    valid_events = {}

    for key, info in merged_json.items():
        period = info["period"]

        if len(period) > clean_len:
            valid_events[key] = info
        else:
            short_events.append(key)

    log("\n—— ❌ Removed events lasting at most 3 frames ——")
    log(short_events if short_events else "None")

    if not valid_events:
        log("⚠️ All events are too short; returning an empty result.")
        return {}

    # ============================================================
    # 2. Sum the period frame counts for each prefix.
    # ============================================================
    prefix_total_frames = {}

    for key, info in valid_events.items():
        pref = key.split("_")[0]
        period_len = len(info["period"])

        prefix_total_frames[pref] = prefix_total_frames.get(pref, 0) + period_len

    log("\n—— 📊 Total frame count by prefix ——")
    log(prefix_total_frames)

    # Find the prefix with the largest total period frame count.
    dominant_prefix = max(prefix_total_frames, key=prefix_total_frames.get)

    log(f"\n🎯 Selected anomalous action prefix (by total frame count): {dominant_prefix}")

    # ============================================================
    # 3. Keep only events matching dominant_prefix.
    # ============================================================
    cleaned_json = {
        key: info
        for key, info in valid_events.items()
        if key.startswith(dominant_prefix)
    }

    removed_other_prefix = [
        key for key in valid_events
        if not key.startswith(dominant_prefix)
    ]

    log("\n—— ❌ Removed events with nonmatching prefixes ——")
    log(removed_other_prefix if removed_other_prefix else "None")

    # ============================================================
    # 4. Final output.
    # ============================================================
    log("\n============== ✅ Final retained events ==============")
    for key in cleaned_json:
        log(f"{key}  {len(cleaned_json[key]['period'])} frames")

    return cleaned_json


import os

def clean_merged_events_continuity(merged_json, vid_name=None, clean_len=3):
    """
    Input:
        merged_json : { event_key : {"period": [...] } }
    
    Returns:
        cleaned_json: Filtered JSON.
        
    Updated core logic: choose the dominant anomaly by maximum continuous length rather than total frame count.
    """

    # --- 0. Helper setup ---
    # Provide logging behavior; use print if no external get_logger is available.
    logger = None
    if vid_name is not None:
        try:
            # Assume this function is available externally; ignore it otherwise.
            logger = get_logger(vid_name)
        except:
            pass

    def log(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    # Helper: extract a frame number from a path.
    def get_frame_idx(path):
        try:
            # Assume paths have the form .../0123.jpg or .../0123_obj.jpg.
            filename = os.path.basename(path)
            frame_str = filename.split('.')[0].split('_')[0]
            return int(frame_str)
        except:
            return -1

    # Helper: compute the maximum continuous length of a set of frame numbers.
    def calculate_max_continuous_span(frame_list, tolerance=5):
        if not frame_list:
            return 0
        
        # Remove duplicates and sort.
        sorted_frames = sorted(list(set(frame_list)))
        if not sorted_frames:
            return 0

        max_span = 0
        current_span = 0
        
        # Iterate to calculate continuity.
        for i in range(len(sorted_frames)):
            if i == 0:
                # The first frame counts as length 1.
                current_span = 1 
                continue
            
            diff = sorted_frames[i] - sorted_frames[i-1]
            
            # Treat frames as continuous if the frame-number gap is within the tolerance.
            if diff <= tolerance:
                current_span += diff 
            else:
                # On a break, finalize the preceding segment and reset.
                max_span = max(max_span, current_span)
                current_span = 1
        
        # Finalize the last segment.
        max_span = max(max_span, current_span)
        return max_span

    log("============== 🧹 Start event filtering (continuity first) ==============")
    log(f"Input event count: {len(merged_json)}")

    # ============================================================
    # 1. Remove individual events that are too short (basic filter).
    # ============================================================
    short_events = []
    valid_events = {}

    for key, info in merged_json.items():
        period = info["period"]
        if len(period) > clean_len:
            valid_events[key] = info
        else:
            short_events.append(key)

    log("\n—— ❌ Removed fragmented events of length <= {} ——".format(clean_len))
    log(short_events if short_events else "None")

    if not valid_events:
        log("⚠️ All events are too short; returning an empty result.")
        return {}

    # ============================================================
    # 2. Compute the maximum continuous length per prefix (core update).
    # ============================================================
    # Structure: { "car": [frame numbers from all car events], "running": [frame numbers from all running events] }
    prefix_all_frames = {}

    # 2.1 Collect all frame numbers.
    for key, info in valid_events.items():
        pref = key.split("_")[0]
        if pref not in prefix_all_frames:
            prefix_all_frames[pref] = []
        
        # Extract every frame number from the current event.
        frames = [get_frame_idx(p) for p in info["period"]]
        prefix_all_frames[pref].extend(frames)

    # 2.2 Compute continuity scores.
    prefix_scores = {}
    log("\n—— 📊 Continuity scores by prefix (Max Continuous Span) ——")
    
#    Set the total-length weight (recommended range: 0.1-0.5).
    # A weight of 0.2 makes five additional scattered frames equivalent to one continuous frame.
    length_weight = 0.2 

    for pref, frames in prefix_all_frames.items():
        # 1. Base score: maximum continuous span (primary feature).
        # tolerance=2 allows a two-frame interruption.
        max_span = calculate_max_continuous_span(frames, tolerance=2)
        
        # 2. Auxiliary score: total frame count (quantity feature).
        total_count = len(frames)
        
        # 3. Weighted combination.
        # Formula: Score = Max_Span + (Total_Count * Weight).
        final_score = max_span + (total_count * length_weight)
        
        prefix_scores[pref] = final_score
        
        log(f"  - {pref}: Final score {final_score:.1f} = continuous span {max_span} + compensation {total_count}x{length_weight}")
    # ============================================================
    # 3. Select the dominant anomaly and filter.
    # ============================================================
    if not prefix_scores:
        return {}

    # Find the prefix with the highest score.
    dominant_prefix = max(prefix_scores, key=prefix_scores.get)
    max_score = prefix_scores[dominant_prefix]

    log(f"\n🎯 Selected dominant anomaly prefix: [{dominant_prefix}] (score: {max_score})")

    # Keep only events with this prefix.
    cleaned_json = {
        key: info
        for key, info in valid_events.items()
        if key.startswith(dominant_prefix)
    }

    removed_other_prefix = [
        key for key in valid_events
        if not key.startswith(dominant_prefix)
    ]

    log("\n—— ❌ Removed events outside the dominant anomaly class ——")
    log(removed_other_prefix if removed_other_prefix else "None")

    # ============================================================
    # 4. Final output.
    # ============================================================
    log("\n============== ✅ Final retained events ==============")
    for key in cleaned_json:
        log(f"{key}  {len(cleaned_json[key]['period'])} frames")

    return cleaned_json



def filter_short(evidence_map, group_by_prefix=True, clean_len=3):
    """
    Filter out events with at most 3 evidence items.

    Args:
        evidence_map (dict): {key: [evidence_image_paths]}

    Returns:
        dict: Filtered evidence_map.
    """
    if group_by_prefix:
        filtered_map = {
            k: v for k, v in evidence_map.items()
            if len(v) > clean_len
        }
        return filtered_map
    else:
        return evidence_map
# ==============================================================
# 11. Main workflow (core processing).
# ==============================================================
from typing import Dict, Any, List, Set

from typing import Dict, List, Set, Any

def filter_cart_overlaps_by_path(evidence_map_dict: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
    """
    Clean evidence_map based on overlapping paths.
    
    Core assumption: evidence_map_dict values (v) are path lists, i.e. {key: [path1, path2, ...]}.

    Logic:
    1. Collect all frame names recorded for target vehicles (bicycle, car, etc.).
    2. Iterate over 'cart' records and remove entries whose frame names overlap with vehicles (preserving the remaining original paths).
    3. Delete the key if a 'cart' record becomes empty.

    Args:
        evidence_map_dict (Dict[str, List[Any]]): Original record dictionary.

    Returns:
        Dict[str, List[Any]]: Cleaned record dictionary.
    """
    
    target_prefixes = ['bicycle', 'vehicle', 'motorcycle', 'car']

    # --- Helper: extract frame names for comparison ---
    def extract_framename(path: str) -> str:
        """Extract the frame name for comparison from a full path using the supplied delimiter logic."""
        filename = path.split("/")[-1]
        return filename.split("_")[0]
    
    # 1. First pass: collect frame names for all target vehicles.
    all_vehicle_framenames: Set[str] = set()
    
    for key, paths in evidence_map_dict.items(): # paths is already List[str].
        # Exclude 'cart' records.
        if key.startswith('cart'):
            continue
        
        # Check whether the key belongs to a target vehicle class.
        if any(key.startswith(prefix) for prefix in target_prefixes):
            # paths is the path list itself.
            framenames = [extract_framename(path) for path in paths]
            all_vehicle_framenames.update(framenames)
            
    # 2. Second pass: filter cart records.
    filtered_map = evidence_map_dict.copy()
    keys_to_delete: List[str] = []

    for key, cart_paths in evidence_map_dict.items(): # cart_paths is the path list itself.
        if key.startswith('cart'):
            
            new_cart_paths: List[str] = []
            
            for original_path in cart_paths:
                framename = extract_framename(original_path)
                
                # Core logic: retain the original path if its frame name is not in the vehicle frame-name set.
                if framename not in all_vehicle_framenames:
                    new_cart_paths.append(original_path)
            
            # A. Update the record by assigning the new path list to the key.
            filtered_map[key] = new_cart_paths
            
            # B. Check whether the record should be deleted.
            if not new_cart_paths:
                keys_to_delete.append(key)
                
    # 3. Final cleanup.
    for key in keys_to_delete:
        del filtered_map[key]
        
    return filtered_map

def EMR(result_root, vid_name, version, mem_path, threshold = 0.9, folder=None):
    logger = get_logger(vid_name)
    group_by_prefix = True
    # ======== memory json ========
    try:
        res = json.load(open(mem_path))
    except:
        return
    # res = rewrite_res_vehicle(res, vid_name)
    
    # ======== Evidence root directory ========
    base_folder = f"{result_root}/{vid_name}/{version}"

    # ======== 1. Collect all evidence images ========
    evidence_map = collect_all_res_evidence(res, base_folder)
    # evidence_map = filter_cart_overlaps_by_path(evidence_map)

    evidence_map = filter_short(evidence_map, group_by_prefix=group_by_prefix, clean_len=2)
    # ======== 2. Average CLIP features ========
    feat_dict = compute_avg_clip_features(evidence_map)

    # ======== 3. Visual similarity matrix ========
    keys, sim_matrix = compute_similarity_matrix(feat_dict)

    # ======== 4. Center-frame matrix ========
    center_map = {k: get_center_frame(res[k]["period"]) for k in keys}
    N = len(keys)
    center_dist = np.zeros((N, N), int)

    for i in range(N):
        for j in range(N):
            center_dist[i, j] = abs(center_map[keys[i]] - center_map[keys[j]])

    # ======== 5. Event lengths ========
    # event_length = {k: get_event_length(res[k]["period"]) for k in keys}

    # ======== 6. Fused similarity ========
    sim_new, decay = fuse_similarity(sim_matrix, keys, res, sigma=50)

    # ======== 7. Remove events based on threshold (pairs are no longer used) ========

    clusters = merge_events_strict(vid_name, keys, sim_new, threshold=0.85, group_by_prefix=group_by_prefix)
    print(clusters)
    merged_json = build_merged_event_json(clusters, res)

    # json.dump(merged_json, open("merged_events.json","w"), indent=2)
    cleaned_json = clean_merged_events(merged_json, vid_name, clean_len=3)
    json.dump(cleaned_json, open(f"{folder}/emr_memory_{vid_name}_{version}.json","w"), indent=2)


    new_cleaned_json = clean_merged_events_continuity(merged_json, vid_name, clean_len=3)
    json.dump(new_cleaned_json, open(f"{folder}/emr_new_2_memory_{vid_name}_{version}.json","w"), indent=2)

    # with open(f'{folder}/real_test_{version}.json', "w") as f:
    #     json.dump(
    #         json_real,
    #         f,
    #         indent=2
    #     )


# # ==============================================================
# # 12. Main entry point.
# # ==============================================================
# if __name__ == "__main__":
#     from logger import setup_logger, get_logger
#     VID_NAME = '01_0015'
#     VERSION = 'v10'
#     mem_path = f"/path/to/your/peer_vad_workspace/resource/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"
#     logger, log_file = setup_logger(VID_NAME, VERSION)

#     EMR(vid_name = VID_NAME, version=VERSION, mem_path=mem_path, 
#         threshold = 0.5, folder=f"/path/to/your/peer_vad_workspace/resource/result/{VID_NAME}")
