import os
import re
import json
from collections import defaultdict

import numpy as np
from PIL import Image
import torch
import clip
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
# 5. Load CLIP on the first feature extraction.
# ==============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = None
preprocess = None


def _ensure_clip_loaded():
    """Load the unchanged CLIP encoder only when image features are requested."""
    global clip_model, preprocess
    if clip_model is None:
        clip_model, preprocess = clip.load("ViT-B/32", device=device)


def extract_clip_feat(img_path):
    _ensure_clip_loaded()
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
# 8. Fuse visual similarity with temporal boundary decay.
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
    
    # Preserve clustering progress output.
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
# 9. Main workflow (core processing).
# ==============================================================


def EMR(result_root, vid_name, version, mem_path, threshold = 0.9, folder=None):
    logger = get_logger(vid_name)
    group_by_prefix = True
    # ======== memory json ========
    try:
        with open(mem_path) as memory_file:
            res = json.load(memory_file)
    except:
        return
    
    # ======== Evidence root directory ========
    base_folder = f"{result_root}/{vid_name}/{version}"

    # ======== 1. Collect all evidence images ========
    evidence_map = collect_all_res_evidence(res, base_folder)

    evidence_map = filter_short(evidence_map, group_by_prefix=group_by_prefix, clean_len=2)
    # ======== 2. Average CLIP features ========
    feat_dict = compute_avg_clip_features(evidence_map)

    # ======== 3. Visual similarity matrix ========
    keys, sim_matrix = compute_similarity_matrix(feat_dict)

    # ======== 4. Fused similarity ========
    sim_new, decay = fuse_similarity(sim_matrix, keys, res, sigma=50)

    # ======== 5. Merge eligible events ========

    clusters = merge_events_strict(vid_name, keys, sim_new, threshold=0.85, group_by_prefix=group_by_prefix)
    print(clusters)
    merged_json = build_merged_event_json(clusters, res)

    cleaned_json = clean_merged_events(merged_json, vid_name, clean_len=3)
    with open(f"{folder}/emr_memory_{vid_name}_{version}.json", "w") as output_file:
        json.dump(cleaned_json, output_file, indent=2)


    new_cleaned_json = clean_merged_events_continuity(merged_json, vid_name, clean_len=3)
    with open(f"{folder}/emr_new_2_memory_{vid_name}_{version}.json", "w") as output_file:
        json.dump(new_cleaned_json, output_file, indent=2)
