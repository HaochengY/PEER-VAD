from paths import DATA_ROOT, WORK_ROOT, YOLO_WEIGHTS
from utils import *
from groundingdino_api import *
from checker import *
import re
import itertools
from logger import get_logger
import traceback
import os
import re

def get_last_evidence(video_id, frame_name, action):
    """
    Find all folders whose names start with action in the specified GroundingDINO result directory,
    collect their frame numbers, and return the full path of the frame nearest to frame_name.
    """

    root = f"{DATA_ROOT}/shanghaitech/selfmodify/crop/{video_id}/result"

    if not os.path.isdir(root):
        print(f"❌ Path does not exist: {root}")
        return None

    # 1. Extract the current frame ID from the input frame_name
    base_nums = re.findall(r"(\d+)", frame_name)
    if not base_nums:
        return None
    base = int(base_nums[-1])

    # 2. Find all subdirectories whose names start with action
    action_folders = [
        os.path.join(root, d) for d in os.listdir(root)
        if d.startswith(action) and os.path.isdir(os.path.join(root, d))
    ]

    if not action_folders:
        return None

    # 3. Collect all candidate frames (fid, full_path)
    candidates = []

    for folder in action_folders:
        for f in os.listdir(folder):
            if f.endswith(".jpg") or f.endswith(".png"):
                nums = re.findall(r"(\d+)", f)
                if nums:
                    fid = int(nums[-1])
                    full_path = os.path.join(folder, f)
                    candidates.append((fid, full_path))

    if not candidates:
        return None

    # 4. Find the fid closest to base
    fid_best, fpath_best = min(candidates, key=lambda x: abs(x[0] - base))

    return fpath_best




def get_key(new_memory, action, fixed=False):
    if not fixed:
        existing_keys = [k for k in new_memory.keys() if k.startswith(action)]
        if not existing_keys:
            return f"{action}_1"
        else:
            return f"{action}_{len(existing_keys) + 1}"
    else:
        action = f'refind_{action}'
        existing_keys = [k for k in new_memory.keys() if k.startswith(action)]
        if not existing_keys:
            return f"{action}_1"
        else:
            return f"{action}_{len(existing_keys) + 1}"
        

def normalize_action(action: str, image_path: str, VID_NAME: str):
    """
    Map the different action names to standard classes:
    'skateboard', 'bicycle', 'car', 'cart', 'running', or 'unknown'
    """
    action = action.lower().strip()
    # 🛹 Skateboarding class
    if action in ("skateboarding", "skating", "skateboard"):
        return "skateboard"
    # 🚲 Cycling class
    if action in ("riding", "riding_bicycle", "cycling"):
        return "bicycle"

    if action in [ "motorcycle", "cart", "car"]:
        return action
    # 🏃‍♂️ Running class
    if action in ("running", "jogging", "run", "lying", "jumping"):
        return "running"
    # ❓ Unknown
    if action == "unknown":
        return "unknown"

    # If no rule matches
    return action



def upload_memory(new_memory, img_name, evidence_path, action, VID_NAME, VERSION, benchmark, save_p=None):
    """
    Update memory:
    - If contiguous with the preceding segment, merge them and remove the later segment;
    - Otherwise, start a new action_n segment.
    """
    logger = get_logger(VID_NAME)

    if not new_memory:
        new_memory = {}
    stop = False
    # Initialize this action if it does not exist
    if action not in new_memory:
        new_memory[action] = {"period": [img_name]}
        logger.info(f"Created {action} -> {img_name}")
    else:
        if img_name not in new_memory[action]["period"]:
            new_memory[action]["period"].append(img_name)
            new_memory[action]["period"].sort(
                key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
            )
            logger.info(f"Added a contiguous frame {img_name} -> {action}")
        else:
            stop = True
    key = action

    # Check whether this action can be merged with the preceding action (for example, action="bicycle_2")
    if "_" in action:
        base, idx = action.rsplit("_", 1)
        if idx.isdigit() and int(idx) > 1:
            prev_key = f"{base}_{int(idx) - 1}"
            if prev_key in new_memory:
                last_frame_prev = float(new_memory[prev_key]["period"][-1][-7:-4])
                first_frame_curr = float(new_memory[action]["period"][0][-7:-4])

                
                if first_frame_curr <= last_frame_prev + 1:
                    logger.info(f"🔗 Contiguous segments detected: merging {prev_key} + {action}")
                    new_memory[prev_key]["period"].extend(new_memory[action]["period"])
                    new_memory[prev_key]["period"] = list(set(dict.fromkeys(new_memory[prev_key]["period"])))
                    new_memory[prev_key]["period"].sort(
                        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
                    )
                    del new_memory[action] 
                    key = prev_key
                    stop = True

    # 1118: Save evidence:
    if evidence_path:
        evidence_dir = os.path.dirname(evidence_path)
        final_dir = evidence_dir.replace("cache", f"result/{key}")
        os.makedirs(final_dir, exist_ok=True)   # ⭐ Create the directory automatically
        final_path = evidence_path.replace("cache", f"result/{key}")
        shutil.copy2(evidence_path, final_path)
        logger.info(f"Saved evidence to {final_path}")
    # Save

    # ⭐⭐ Add a generation timestamp at the event level
    from datetime import datetime
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for evt_data in new_memory.values():
        evt_data["generated_time"] = current_time
    save_dir = f"{WORK_ROOT}/resource/result/{benchmark}/{VID_NAME}"
    os.makedirs(save_dir, exist_ok=True)
    if not save_p:
        save_path = os.path.join(save_dir, f"original_memory_{VID_NAME}_{VERSION}.json")
    else:
        save_path = os.path.join(save_dir, save_p)

    with open(save_path, "w") as f:
        json.dump(
            dict(sorted(new_memory.items(), key=sort_key_event)),
            f,
            indent=2
        )
    logger.info(f"Memory saved successfully: {os.path.basename(img_name)} to {save_path}")
    length = len(new_memory[key]["period"])
    tol = get_tol(length)
    return key, new_memory, stop, tol



def eval_frame_for_action(
    model, 
    tokenizer,
    processor,
    action,
    prev_path,
    frame_name,
    appearance,
    VID_NAME,
    CROP_DIR,
    STATS,
    prev_evidence
):
    """
    Detect the given action in the single frame prev_path and return:
        s_action: Whether small-object/posture detection is anomalous (bool)
        s_obj   : Whether YOLO object detection is anomalous (bool)
        s_opt   : Whether optical-flow/speed detection is anomalous (bool)
        action_result : DINO/small-object score (numeric)
        yolo_result   : YOLO confidence (numeric)
        optical_result: Optical-flow/speed score (numeric or None)
        prev_evidence: Updated evidence (used by check_dino_result)
    """
    frame_evidence_dir = os.path.join(CROP_DIR, appearance)
    logger = get_logger(VID_NAME)

    s_action = False
    s_obj = False
    s_opt = False
    action_result = -1.0
    yolo_result = -1.0
    optical_result = None  # Not used by every class

    # === 1) Skateboard ===
    if action == "skateboard":
        run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance=appearance)
        s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
            frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="skateboard", prev_evidence=prev_evidence
        )
    # === 2) Cart ===
    elif action == "cart":
        s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
            frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="cart", prev_evidence=prev_evidence
        )
        if not action_result:
            # Run grounding again if the first attempt finds nothing
            run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="Cart", appearance=appearance)
            s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
                frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="cart", prev_evidence=prev_evidence
            )

    # === 3) Bicycles / vehicles ===
    elif action in ["bicycle", "car", "motorcycle"]:
        yolo_result, prev_evidence = check_obj_confidence_yolo(
            image_path=prev_path,
            obj=action,
            VID_NAME=VID_NAME, 
            CROP_DIR=CROP_DIR,
            model_path=f"{YOLO_WEIGHTS}",
            device="cuda"
        )
        s_obj = (yolo_result is not None) and (yolo_result >= 0.3)

        # Bicycle: if YOLO finds nothing, try DINO once more
        logger.info("Bicycle: if YOLO finds nothing, try DINO once more")
        if action == "bicycle" and not s_obj:
            run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance=appearance)
            s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
                frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="bicycle", prev_evidence=prev_evidence
            )

        # Vehicles: stationary vehicles are not treated as anomalies
        if action in ["car", "bicycle"]:
            is_stable = check_car_speed(VID_NAME, prev_path, action)
            if is_stable:
                s_obj = False
                s_opt = False

    # === 4) Human posture classes: running / jumping / fighting ===
    elif action in ["running", "jumping", "fighting"]:

        run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance=appearance)
        # Treat posture as a single anomaly type
        s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
            frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="posture", prev_evidence=prev_evidence
        )
        label = 'person'
        if not s_action:
            optical_result, prev_evidence = check_speed(VID_NAME, CROP_DIR, frame_name, label)
            s_opt = optical_result >= 0.8 if optical_result else False
    # === 4) Human posture classes: running / jumping / fighting ===
    elif action in ["segway"]:
        run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance=appearance)
        # Treat posture as a single anomaly type
        s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
            frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="segway", prev_evidence=prev_evidence
        )

    # Other actions: do not run detection for now; keep False
    else:
        pass

    return {
        "s_action": s_action,
        "action": action,
        "s_obj": s_obj,
        "s_opt": s_opt,
        "action_result": action_result,
        "yolo_result": yolo_result,
        "optical_result": optical_result,
        "prev_evidence": prev_evidence,
    }


def rollback_for_action(
    mode,
    model,
    tokenizer,
    processor,
    direction,
    action,
    cur_action,          # Final label written to memory (originally cur_action)
    appearance,
    img_path,
    VID_NAME,
    VERSION,
    CROP_DIR,
    STATS,
    benchmark,
    memory,
    new_memory,
    start_frame,
    end_frame,
    prev_evidence,
    max_fail_streak,
    rollback_frames=200,
):
    """
    Backtrack from the current img_path to look for earlier evidence of this action.
    On success:
        - Recover missed_frames
        - Update new_memory / memory
    Returns:
        stop_flag: Whether the caller should stop early
        prev_evidence: Updated evidence
        max_fail_streak: May be updated by upload_memory and is returned to the caller
    """
    logger = get_logger(VID_NAME)
    current_path = img_path
    missed_frames = []
    fail_count = 0
    stop_flag = False

    for step in range(rollback_frames):
        if direction == 'backward':
            if mode == 'usr' and start_frame:
                if start_frame == current_path:
                    break
            if step == 0:
                prev_path = current_path
            else:
                prev_path = find_last_frame(current_path)
            symbol = "↩️ Backtrack to the previous frame "
        elif direction == 'forward':
            if mode == 'usr' and end_frame:
                if end_frame == current_path:
                    break
            if step == 0:
                prev_path = current_path
            else:
                prev_path = find_next_frame(current_path)
            symbol = "↩️ Advance to the next frame"


        if not prev_path:
            logger.warning("No previous frame found, stopping rollback.")
            stop_flag=True
            break
        if step > 0:
            if is_frame_revised_by_prefix(cur_action, prev_path, new_memory):
                logger.info(f"{prev_path} has already been revised by another {action.split('_')[0]} event, skip.")
                break

        # === If the frame is already in memory and has already been labeled with this action ===
        if prev_path in memory:
            # ===== 1118 change: do not link segments when encountering existing memory=====
            # prev_action_list = memory[prev_path].get("action", [])
            # if action in prev_action_list:
            #     logger.info(f"🛑 Frame {prev_path} already has action {action} in memory, end rollback here.")
            #     # Recover the previously missed frames
            #     if missed_frames:
            #         logger.info(f"🔄 Found {action} again — recovering {len(missed_frames)} missed frames.")
            #         for missed_path in missed_frames:
            #             pass
            #             # upload_memory(new_memory, missed_path, appearance, cur_action, VID_NAME, VERSION)
            #         missed_frames.clear()
            #     # Do not stop the caller; only this rollback has reached its limit
            #     return False, prev_evidence, max_fail_streak

            # else:
            #     # The frame has memory but not this action, so the action can be appended
            #     prev_action_list.append(action)
            #     logger.info(f"Update actions for {prev_path}: {prev_action_list}")
            # ===== End of the 1118 change========
            pass
        logger.info(f"{symbol} step {step+1}: {prev_path}")

        frame_name = prev_path.split(".")[0][-3:]
        # === 1125
        if new_memory and not prev_evidence:
            prev_evidence = get_last_evidence(VID_NAME, frame_name, action) 
            logger.info(f"Update prev_evidence for action {action} to {prev_evidence} for the next detection")
        # === Run detection on this frame ===
        eval_result = eval_frame_for_action(
            model=model, 
            tokenizer=tokenizer,
            processor=processor,
            action=action,
            prev_path=prev_path,
            frame_name=frame_name,
            appearance=appearance,
            VID_NAME=VID_NAME,
            CROP_DIR=CROP_DIR,
            STATS = STATS,
            prev_evidence=prev_evidence,
        )
        # Retrieve the updated evidence
        prev_evidence = eval_result["prev_evidence"]

        s_action = eval_result["s_action"]
        action = eval_result["action"]
        s_obj = eval_result["s_obj"]
        s_opt = eval_result["s_opt"]
        action_result = eval_result["action_result"]
        yolo_result = eval_result["yolo_result"]
        optical_result = eval_result["optical_result"] 
        optical_result = float(f"{optical_result:.4f}") if optical_result is not None else None

        # === Determine whether an anomaly was detected overall ===
        detect_flag = bool(s_action or s_obj or s_opt)
        detect_emoji = "🏆" if detect_flag else "❌"
        if frame_name == '233':
            pass
        logger.info(f"========== frame {frame_name} ===========")
        logger.info(f" Evidence path: {prev_evidence}")
        logger.info(f" Small-object score: {action_result}, anomalous: {s_action}")
        logger.info(f" YOLO score: {yolo_result}, anomalous: {s_obj}")
        logger.info(f" Optical-flow score: {optical_result}, anomalous: {s_opt}")
        logger.info(f" Overall anomalous: {detect_emoji} {detect_flag}")
        if detect_flag:
            logger.info(f" Anomaly type: {action}")

        logger.info("=================================")

        if detect_flag:
            # First recover the frames missed along the way
            if missed_frames:
                logger.info(f"🔄 Found {action} again — recovering {len(missed_frames)} missed frames.")
                # Start of the 1118 change: do not recover missing frames because they lack evidence=====
                # for missed_path in missed_frames:
                #     upload_memory(new_memory, missed_path, appearance, cur_action, VID_NAME, VERSION)
                # # End of the 1118 change ======
                missed_frames.clear()
            # Then write the current frame to memory
            _, new_memory, stop_flag, max_fail_streak = upload_memory(
                new_memory, prev_path, prev_evidence, cur_action, VID_NAME, VERSION, benchmark
            )
            # if stop_flag:
            #     # The caller can use stop_flag to decide whether to exit early overall
            #     return True, prev_evidence, max_fail_streak, new_memory

            # Detection succeeded; reset the failure count and continue backtracking
            current_path = prev_path
            fail_count = 0
            continue

        # === No detection: increment fail and add the frame to missed_frames ===
        fail_count += 1
        missed_frames.append(prev_path)
        logger.info(f"⚠️ No {action} in {prev_path} (fail streak {fail_count}/{max_fail_streak})")
        current_path = prev_path

        if fail_count >= max_fail_streak:
            logger.info(f"🛑 Consecutively failed {max_fail_streak} times. Stopping rollback.")
            break

    return stop_flag, prev_evidence, max_fail_streak, new_memory




def clean_memory(VID_NAME, memory_path, mode='max'):
    logger = get_logger(VID_NAME)
    new_memory = json.load(open(memory_path))
    if 'original' not in memory_path:
        raise ValueError()
    else:
        cleaned_path = memory_path.replace("original_memory", f"{mode}_memory")
    with open(memory_path, "w") as f:
        json.dump(
            new_memory,
            f,
            indent=2
        )
    def extract_frames(obj):
        frames = []
        for path in obj["period"]:
            num = int(re.search(r'(\d+)\.jpg$', path).group(1))
            frames.append(num)
        return set(frames)

    # Compute IoU
    def iou(a, b):
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union > 0 else 0.0

    # Build the frame sets
    frame_sets = {k: extract_frames(v) for k, v in new_memory.items()}
    # Compute pairwise IoU
    del_keys = []
    # ious = {}
    for (k1, k2) in itertools.combinations(frame_sets.keys(), 2):
        val = iou(frame_sets[k1], frame_sets[k2])
        # if val > 0:
        iou_ = round(val, 3)
        l1 = len(frame_sets[k1])
        l2 = len(frame_sets[k2])
        if l1 <= 3:
            del_keys.append(k1)
        if l2 <= 3:
            del_keys.append(k2)
        # ious[(k1, k2)] = iou
        if iou_ > 0.5:

            del_key = k2 if l1 >l2 else k1
            del_keys.append(del_key)
        


    del_keys = list(set(del_keys))
    for item in del_keys:
        del frame_sets[item]
        logger.info(f"Removing an anomaly that is too short or overlaps excessively: {item}")
    keys = list(frame_sets.keys())

    res = {k: v for k, v in new_memory.items() if k in keys}

    # sorted_data = dict(sorted(res.items(), key=lambda x: x[1]['period'][0]))

    from collections import defaultdict

    counts = defaultdict(int)

    for k, v in res.items():
        counts[k] += len(v["period"])

    counts = dict(counts)
    if counts:
        if mode == 'ratio':
            try:
                logger.info(f"Event counts: {counts}")


                # 1️⃣ Aggregate by class prefix
                merged = defaultdict(int)
                for key, val in counts.items():
                    base = key.split("_")[0]
                    merged[base] += val

                # 2️⃣ Compute the ratios
                total_events = sum(merged.values())
                ratios = {
                    k: (v / total_events if total_events > 0 else 0)
                    for k, v in merged.items()
                }

                # 3️⃣ Find classes accounting for more than 40%
                high_ratio_classes = [k for k, r in ratios.items() if r > 0.4]

                logger.info(f"\nAggregated counts: {dict(merged)}")
                logger.info(f"Classes accounting for more than 40%: {high_ratio_classes}")

                # 4️⃣ Build a filtered subdictionary (keep original keys belonging to these classes)
                key_list = [k for k in counts.keys() if k.split("_")[0] in high_ratio_classes]
                filtered = {k: new_memory[k] for k in key_list if k in new_memory}
                # print(f"\n✅ Selected subdictionary filtered{filtered}")

            except Exception as e:
                print("⚠️ Aggregation and filtering failed. Error details follow:")
                traceback.print_exc()
        elif mode == 'max':
            try:
                logger.info(f"Event counts: {counts}")

                # 1️⃣ Aggregate by prefix (xxx_1, xxx_2 -> xxx)
                merged = defaultdict(int)
                for key, val in counts.items():
                    base = key.split("_")[0]
                    merged[base] += val

                logger.info(f"Aggregated counts: {dict(merged)}")

                # 2️⃣ Find the class with the highest count (select only one)
                max_class = max(merged, key=merged.get)
                logger.info(f"Selected class with the highest count: {max_class}")

                # 3️⃣ Select all original keys belonging to this class
                key_list = [k for k in counts.keys() if k.split("_")[0] == max_class]

                # 4️⃣ Build the filtered subdictionary
                filtered = {k: new_memory[k] for k in key_list if k in new_memory}
            except Exception as e:
                logger.error(f"Error while processing counts: {e}")
    else:
        print("⚠️ counts is empty; no anomalous events were detected.")
        filtered = {}
    with open(cleaned_path, "w") as f:
        json.dump(
            dict(sorted(filtered.items(), key=lambda x: x[0])),
            f,
            indent=2
        )
    return filtered



def usr(VID_NAME, memory_path):
    logger = get_logger(VID_NAME)
    new_memory = json.load(open(memory_path))
    categories = sorted({k.split("_")[0] for k in new_memory.keys()})

    results = []  # Final output list; each item is a dictionary

    for cate in categories:
        # Select segments for the current class
        items = {k: v for k, v in new_memory.items() if k.startswith(cate)}

        # Extract the start and end frame numbers of each segment
        periods = []
        for k, v in items.items():
            start = int(re.search(r'(\d+)\.jpg$', v['period'][0]).group(1))
            end = int(re.search(r'(\d+)\.jpg$', v['period'][-1]).group(1))
            periods.append((k, start, end))

        # Sort by the start frame
        periods.sort(key=lambda x: x[1])

        # Iterate over adjacent segments and compute the gap and the longer neighboring segment
        for i in range(len(periods) - 1):
            _, prev_start, prev_end = periods[i]
            _, next_start, next_end = periods[i + 1]

            blank_start = prev_end + 1
            blank_end = next_start - 1
            if blank_start > blank_end:
                continue  # No gap

            left_len = prev_end - prev_start + 1
            right_len = next_end - next_start + 1
            max_len = max(left_len, right_len)

            results.append({
                "type": cate,
                "period": (blank_start, blank_end),
                "mid_frame": f"{DATA_ROOT}/shanghaitech/testing/frames/{VID_NAME}/{int((blank_start+blank_end)/2):03d}.jpg" ,
                "max_length": max_len
            })
    
    res = {}
    for item in results:
        key = item['mid_frame']
        action = item['type']
        length = item['max_length']
        blank_start = item['period'][0]
        blank_end = item['period'][1]

        res[key] = {"appearance": 'arbitrary',
                    "action": [action],
                    'length':length,
                    'start':f"{DATA_ROOT}/shanghaitech/testing/frames/{VID_NAME}/{blank_start:03d}.jpg",
                    'end':f"{DATA_ROOT}/shanghaitech/testing/frames/{VID_NAME}/{blank_end:03d}.jpg"}
        logger.info(f"Processing potential anomaly {key}, action {action}, gap endpoints: {blank_start}~{blank_end}")
    return res


