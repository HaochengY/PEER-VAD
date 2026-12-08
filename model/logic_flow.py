from utils import *
from groundingdino_api import *
from model.checker import *
import re
import itertools
from logger import get_logger
import traceback
import os
import re
from model.decision_engine import *

def normalize_action(action: str):
    """
    Normalize action names to canonical classes:
    'skateboard', 'bicycle', 'car', 'cart', 'running', or 'unknown'.
    """
    action = action.lower().strip()
    # 🛹 Skateboard classes.
    if action in ("skateboarding", "skating", "skateboard"):
        return "skateboard"
    # 🚲 Bicycle classes.
    if action in ("riding", "riding_bicycle", "cycling"):
        return "bicycle"

    if action in [ "motorcycle", "cart", "car"]:
        return action
    # 🏃‍♂️ Running classes.
    if action in ("posture","running", "jogging", "run", "lying", "jumping"):
        return "posture"
    # ❓ Unknown.
    if action == "unknown":
        return "unknown"

    # Fallback if no rule matches.
    return action

def get_last_evidence(result_root, video_id, frame_name, action):
    """
    Find all directories whose names start with action under the specified GroundingDINO result directory.
    Collect their frame numbers and return the full path of the frame nearest to frame_name.
    """

    root = f"{result_root}/{video_id}"

    if not os.path.isdir(root):
        print(f"❌ Path does not exist: {root}")
        return None

    # 1. Extract the current frame ID from frame_name.
    base_nums = re.findall(r"(\d+)", frame_name)
    if not base_nums:
        return None
    base = int(base_nums[-1])

    # 2. Find all subdirectories whose names start with action.
    action_folders = [
        os.path.join(root, d) for d in os.listdir(root)
        if d.startswith(action) and os.path.isdir(os.path.join(root, d))
    ]

    if not action_folders:
        return None

    # 3. Collect all candidate frames as (fid, full_path).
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

    # 4. Find the fid nearest to base.
    fid_best, fpath_best = min(candidates, key=lambda x: abs(x[0] - base))
    if 'yolo' in fpath_best:
        pass
    return fpath_best



def eval_frame_for_action(
    dataset,
    detector,          # AnomalyDetector instance.
    action,
    prev_path,         # Path to the full original image.
    frame_name,
    appearance,
    VID_NAME,
    CROP_DIR,
    STATS,
    state      # Previous-frame evidence (for ReID).
):
    logger = get_logger(VID_NAME)
    cached_result = detector.get_cached_result(frame_name, action)
    if cached_result:
        logger.info(f"♻️ Using cached result for Frame:{frame_name} / Action:{action}")
        # Although the result is reused, tracking may require updating prev_evidence.
        # (For strict application logic, return directly here and let the caller handle it.)
        cached_result['cache'] = True
        return cached_result
    frame_evidence_dir = os.path.join(CROP_DIR, appearance)

    # 1. Initialize the scorecard.
    scores = ExpertScores()
    if frame_name == '275':
        pass

    is_anomaly = False
    reason = 'No Expert Triggered'
    # ====================================================
    if action in ["skateboard"]:
        try:
            run_expert_yolo(action, prev_path, detector, 
                            VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[YOLO] Detection failed in vehicle: {e}")
        try:
            run_expert_vqa(dataset, action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in skateboard: {e}")

        if scores.vqa_conf > 0.7:
            is_anomaly = True
            reason = f"🚨 [VQA] Skateboard detected with high confidence {scores.vqa_conf}"
        # else:
        #     if scores.yolo_conf > 0.3:
        #         is_anomaly = True
        #         reason = f"🚨 [YOLO] Skateboard detected with high confidence {scores.yolo_conf}"



    elif action in ["cart"]:
        try:
            run_expert_vqa(dataset, action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in cart: {e}")
        if scores.vqa_conf > 0.6:
            is_anomaly = True
            reason = f"🚨 [VQA] Cart detected with high confidence {scores.vqa_conf}"

    elif action in ["vehicle", "car", "motorcycle"]:
        try:
            run_expert_yolo(action, prev_path, detector, 
                            VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[YOLO] Detection failed in vehicle: {e}")
        try:
            run_expert_physics(dataset, action, prev_path, frame_name, detector, 
                               VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[Physics] Detection failed in vehicle: {e}")
        try:
            run_expert_vqa(dataset, action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in vehicle: {e}")

        if scores.yolo_conf > 0.3 :
            if scores.is_static:
                is_anomaly = False
                reason = f"[Physics] Although there is a {action}, it is static, marking as normal."
            else:
                is_anomaly = True
                reason = f"🚨 [YOLO & Physics] {action} detected with confidence {scores.yolo_conf} and it is moving."
        else:
            if not scores.is_static and dataset=='shanghaitech':
                is_anomaly = True
                reason = f"🚨 [Physics] {action} detected vehicle moving with high speed Z-score {scores.speed_val}."
            else:
                is_anomaly = False
                reason = f"[Physics] No {action} detected by YOLO, and speed Z-score {scores.speed_val} is also normal."
                if scores.vqa_conf > 0.5:
                    is_anomaly = True
                    reason = f"🚨 [VQA] {action} detected with confidence {scores.vqa_conf}."




    elif action in ["bicycle"]:
        try:
            run_expert_yolo(action, prev_path, detector, 
                            VID_NAME, CROP_DIR, logger, scores)
        except Exception as e:
            logger.warning(f"[YOLO] Detection failed in vehicle: {e}")

        try:
            run_expert_physics(dataset, action, prev_path, frame_name, detector, 
                               VID_NAME, CROP_DIR, logger, scores)
        except Exception as e:
            logger.warning(f"[Physics] Detection failed in vehicle: {e}")

        try:
            run_expert_vqa(dataset, action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in cart: {e}")
        if dataset == 'shanghaitech':
            vqa_ts = 0.7 
            yolo_ts = 0.3
        elif dataset == 'Ped2':
            vqa_ts = 0.6
            yolo_ts = 0.25

        else:
            vqa_ts = 0


        if scores.yolo_conf > yolo_ts or scores.vqa_conf > 0.7 or scores.real_vqa_conf > vqa_ts:
            if scores.is_static:
                is_anomaly = False
                reason = f"[YOLO & VQA & Physics] Although there is a {action}, it is static, marking as normal."
            else:
                is_anomaly = True
                reason = f"🚨 [YOLO & VQA & Physics] {action} detected with confidence {scores.yolo_conf} and it is moving."
        else:
            reason = f"🚨 [YOLO & VQA & Physics] No {action} detected."

    elif action in ['posture',"running", "jumping", "fighting"]:
        try:
            run_expert_physics(dataset, action, prev_path, frame_name, detector, 
                               VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[Physics] Detection failed in human action: {e}")
        try:
            action = 'posture'
            run_expert_vqa(dataset, action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in human action: {e}")

        if scores.vqa_conf > 0.6:
            is_anomaly = True
            reason = f"🚨 [VQA] {action} detected with confidence {scores.vqa_conf}."
        else:
            if scores.speed_val and scores.speed_val > 0.8:
                is_anomaly = True
                reason = f"🚨 [Physics] {action} detected with high speed Z-score {scores.speed_val}."

    elif action in ["segway"]:
        try:
            run_expert_physics(dataset, action, prev_path, frame_name, detector, 
                               VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[Physics] Detection failed in human action: {e}")

        try:
            run_expert_vqa(dataset, action, prev_path, frame_name, appearance,
                            detector, state, 
                            VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in segway: {e}")

        if scores.vqa_conf > 0.7:
            is_anomaly = True
            reason = f"🚨 [VQA] Segway detected with high confidence {scores.vqa_conf}"
        else:
            pass
    if is_anomaly:
        action = scores.detected_type

        logger.info(f"🚨 [Final Decision] {action} classified as anomalous: {reason}")
    else:
        logger.info(f"[Decision] {action} classified as normal: {reason}")
    result_dict = {
        "s_action": is_anomaly,
        "reason": reason,
        "action": action,

        # Prefer current evidence; otherwise retain previous-frame evidence to preserve the tracking chain.
        "prev_evidence": scores.evidence if scores.evidence else (state.anchor_path if state.is_tracking else None),
        
        # Debug information for inspecting each expert score with print.
        "debug": {
            "yolo": scores.yolo_conf,
            "vqa": scores.vqa_conf,
            "speed": scores.speed_val,
            "static": scores.is_static
        }
    }
    detector.cache_result(frame_name, action, result_dict)
    return result_dict



def rollback_for_action(
    dataset,
    detector,          
    memory_manager,    
    direction,
    action,
    cur_action,        
    appearance,
    img_path,
    VID_NAME,
    CROP_DIR,
    STATS,
    result_root,
    prev_evidence,       # Input: initial evidence path.
    max_fail_streak,
    global_state,
    rollback_frames=200,
):
    """
    Anchor-based backward/forward tracking.
    Maintain cur_anchor_key; assign frames to it unless the track disconnects or creation is forced.
    """
    logger = get_logger(VID_NAME)
    current_path = img_path
    missed_frames = []
    
    # === Initialize the anchor key ===
    # Use the supplied cur_action as the initial anchor if it already exists in Memory.
    # Otherwise use None and create an anchor after the first successful detection.
    cur_anchor_key = cur_action if (cur_action and cur_action in memory_manager.memory) else None
    
    fail_count = 0

    # === Initialize and restore global state ===
    # 1. Try to retrieve the last confirmed evidence from global_state.
    last_confirmed_evidence = global_state.anchor_path if global_state.is_tracking else prev_evidence
    
    # 2. If global_state is empty, try initializing it from prev_evidence.
    if not global_state.is_tracking:
        if prev_evidence and isinstance(prev_evidence, str) and os.path.exists(prev_evidence):
            global_state.initialize(prev_evidence)
            logger.info(f"🔄 [Rollback] Global state empty. Init from input: {os.path.basename(prev_evidence)}")
        else:
            # 3. Try restoring from disk (disk recovery).
            try:
                frame_name_code = img_path.split("/")[-1].split(".")[0] # Assume a filename such as 089.jpg.
                recovered_path = get_last_evidence(result_root, VID_NAME, frame_name_code, action)
                if recovered_path and isinstance(recovered_path, str) and os.path.exists(recovered_path):
                    global_state.initialize(recovered_path)
                    logger.info(f"📂 [Rollback] Recovered from disk: {os.path.basename(recovered_path)}")
            except Exception as e:
                logger.warning(f"⚠️ Disk recovery failed: {e}")
    else:
        logger.info(f"🔄 [Rollback] Continuing with global anchor: {os.path.basename(global_state.anchor_path)}")

    # === Main loop ===
    for step in range(rollback_frames):
        # ---------------------------------------------------------
        # 1. Determine the previous/next frame path.
        # ---------------------------------------------------------
        if direction == 'backward':
            prev_path = current_path if step == 0 else find_last_frame(current_path)
            symbol = "↩️"
        else:
            prev_path = current_path if step == 0 else find_next_frame(current_path)
            symbol = "↪️"

        if not prev_path:
            logger.info("🛑 End of video sequence reached.")
            break

        # Get the frame name for logging and detection.
        frame_name = prev_path.split("/")[-1].split(".")[0]
        # logger.info(f"{symbol} step {step+1}: {frame_name} (Anchor: {cur_anchor_key})")

        # ---------------------------------------------------------
        # 2. Call Eval to detect the current frame.
        # ---------------------------------------------------------
        result = eval_frame_for_action(
            dataset=dataset,
            detector=detector,
            action=action,
            prev_path=prev_path,
            frame_name=frame_name,
            appearance=appearance,
            VID_NAME=VID_NAME,
            CROP_DIR=CROP_DIR,
            STATS=STATS,
            state=global_state
        )
        
        detect_flag = result["s_action"]
        current_frame_evidence_list = result["prev_evidence"]
        cache_hit = result.get("cache", False)
        new_action = result["action"]

        # ---------------------------------------------------------
        # 3. Handle action changes.
        # ---------------------------------------------------------
        if new_action != action:
            logger.info(f"🔀 Action changed: {action} -> {new_action}. Resetting anchor.")
            action = new_action
            # When the action changes, clear the invalid old anchor to trigger creation.
            # cur_anchor_key = None 

        # ---------------------------------------------------------
        # 4. Handle successful detection (hit).
        # ---------------------------------------------------------
        # 4. Handle successful detection.
        if detect_flag:
            if missed_frames: missed_frames.clear()
            
            # Support both single images and image batches.
            if not isinstance(current_frame_evidence_list, list):
                current_frame_evidence_list = [current_frame_evidence_list]

            # Iterate over the evidence.
            for i, evidence in enumerate(current_frame_evidence_list):
                
                # --- A. Determine the arguments for upload ---
                
                # Default: try merging into the current anchor.
                target_preferred_key = cur_anchor_key
                target_force_new = False
                
                # Special case: the second and subsequent batch elements (i > 0)
                # must follow the anchor created by element 0 without forcing a new event.
                if i > 0:
                    target_preferred_key = cur_anchor_key # Use the newly updated anchor.
                    target_force_new = False
                else:
                    # For element 0 (or a single image):
                    # With no anchor (None) and no cache hit, this is a new sequence; MemoryManager should create an event.
                    # MemoryManager CASE 1 handles None automatically, so force_new=False is sufficient here.
                    # An explicit external reset could require force_new=True; no such signal is present here.
                    # Simply pass cur_anchor_key, which may be None.
                    pass
                
                # Path correction logic (unchanged).
                temp_path = prev_path
                try:
                    if isinstance(evidence, str):
                        prev_frame_str = prev_path.split("/")[-1].split(".")[0]
                        cur_frame_str = evidence.split("/")[-1].split("_")[0]
                        if prev_frame_str != cur_frame_str:
                             temp_path = prev_path.replace(prev_frame_str, cur_frame_str)
                except: pass

                # --- B. Call Upload (core operation) ---

                actual_key, stop_flag, _, status = memory_manager.upload(
                    img_name=temp_path,
                    evidence_path=evidence,
                    action=action,
                    preferred_key=target_preferred_key, # Pass the desired anchor.
                    force_new=target_force_new
                )
                
                # --- C. Update the anchor from the Upload result ---
                # Whether status is MERGED, NEW_NO_ANCHOR, or NEW_TOLERANCE,
                # actual_key is the final destination for this frame.
                # Always update the anchor so the next frame or iteration can continue the sequence.
                
                if cur_anchor_key != actual_key:
                    # Optionally log anchor changes.
                    # logger.info(f"⚓ Anchor Update: {cur_anchor_key} -> {actual_key} [{status}]")
                    cur_anchor_key = actual_key
                
                if stop_flag:
                    pass

            # Update the state.
            if current_frame_evidence_list:
                last_confirmed_evidence = current_frame_evidence_list[-1]
            
            fail_count = 0
            current_path = prev_path
            continue

        # 5. Handle detection failure.
        else:
            fail_count += 1
            missed_frames.append(prev_path)
            current_path = prev_path
            
            logger.info(f"❌ Miss streak: {fail_count}/{max_fail_streak}")
            
            if fail_count >= max_fail_streak:
                logger.info(f"🛑 Streak failed. Stopping.")
                break
            
            # There is no need to clear cur_anchor_key here.
            # Retain it so the next successful detection can merge into it (MERGED).
            # If the gap is too long, upload handles it through CASE 4 (NEW_TOLERANCE).

    return last_confirmed_evidence