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
    将各类动作名称统一映射为标准类别：
    'skateboard', 'bicycle', 'car', 'cart', 'running', 或 'unknown'
    """
    action = action.lower().strip()
    # 🛹 滑板类
    if action in ("skateboarding", "skating", "skateboard"):
        return "skateboard"
    # 🚲 自行车类
    if action in ("riding", "riding_bicycle", "cycling"):
        return "bicycle"

    if action in [ "motorcycle", "cart", "car"]:
        return action
    # 🏃‍♂️ 跑步类
    if action in ("running", "jogging", "run", "lying", "jumping"):
        return "running"
    # ❓ 未知
    if action == "unknown":
        return "unknown"

    # 如果不匹配任何规则
    return action

def get_last_evidence(result_root, video_id, frame_name, action):
    """
    在指定 GroundingDINO result 目录下，查找所有以 action 开头的文件夹，
    从其内部收集所有帧编号，返回与 frame_name 最近的那一帧的完整路径。
    """

    root = f"{result_root}/{video_id}"

    if not os.path.isdir(root):
        print(f"❌ 路径不存在: {root}")
        return None

    # 1. 从输入 frame_name 抽取当前 frame id
    base_nums = re.findall(r"(\d+)", frame_name)
    if not base_nums:
        return None
    base = int(base_nums[-1])

    # 2. 找出所有以 action 开头的子文件夹
    action_folders = [
        os.path.join(root, d) for d in os.listdir(root)
        if d.startswith(action) and os.path.isdir(os.path.join(root, d))
    ]

    if not action_folders:
        return None

    # 3. 收集所有候选帧 (fid, full_path)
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

    # 4. 找到 fid 与 base 最接近的
    fid_best, fpath_best = min(candidates, key=lambda x: abs(x[0] - base))
    if 'yolo' in fpath_best:
        pass
    return fpath_best



def eval_frame_for_action(
    detector,          # AnomalyDetector 实例
    action,
    prev_path,         # 原始大图路径
    frame_name,
    appearance,
    VID_NAME,
    CROP_DIR,
    STATS,
    state      # 上一帧的证据(用于ReID)
):
    logger = get_logger(VID_NAME)
    cached_result = detector.get_cached_result(frame_name, action)
    if cached_result:
        logger.info(f"♻️ Using cached result for Frame:{frame_name} / Action:{action}")
        # 注意：虽然结果是复用的，但如果是用于追踪，可能需要更新一下 prev_evidence 
        # (如果业务逻辑严格，这里直接返回即可，外层会处理)
        cached_result['cache'] = True
        return cached_result
    frame_evidence_dir = os.path.join(CROP_DIR, appearance)

    # 1. 初始化分数表
    scores = ExpertScores()
    if frame_name == '275':
        pass

    is_anomaly = False
    reason = 'No Expert Triggered'
    # ====================================================
    if action in ["skateboard"]:
        try:
            run_expert_vqa(action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
            if scores.vqa_conf > 0.7:
                is_anomaly = True
                reason = f"🚨 [VQA] Skateboard detected with high confidence {scores.vqa_conf}"
            else:
                run_expert_yolo(action, prev_path, detector, 
                        VID_NAME, CROP_DIR, logger, scores)
                if scores.yolo_conf > 0.3:
                    is_anomaly = True
                    reason = f"🚨 [YOLO] Skateboard detected with high confidence {scores.yolo_conf}"
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in skateboard: {e}")


    elif action in ["cart"]:
        try:
            run_expert_vqa(action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in cart: {e}")
        if scores.vqa_conf > 0.6:
            is_anomaly = True
            reason = f"🚨 [VQA] Cart detected with high confidence {scores.vqa_conf}"

    elif action in ["car", "motorcycle"]:
        try:
            run_expert_yolo(action, prev_path, detector, 
                            VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[YOLO] Detection failed in vehicle: {e}")
        try:
            run_expert_physics(action, prev_path, frame_name, detector, 
                               VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[Physics] Detection failed in vehicle: {e}")
        try:
            run_expert_vqa(action, prev_path, frame_name, appearance, 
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
            if not scores.is_static:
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
        except:
            logger.warning(f"[YOLO] Detection failed in vehicle: {e}")

        try:
            run_expert_physics(action, prev_path, frame_name, detector, 
                               VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[Physics] Detection failed in vehicle: {e}")

        try:
            run_expert_vqa(action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in cart: {e}")
        if scores.yolo_conf > 0.3 or scores.vqa_conf > 0.7:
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
            run_expert_physics(action, prev_path, frame_name, detector, 
                               VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[Physics] Detection failed in human action: {e}")
        try:
            action = 'posture'
            run_expert_vqa(action, prev_path, frame_name, appearance, 
                           detector, state, 
                           VID_NAME, CROP_DIR, STATS, logger, scores)
        except Exception as e:
            logger.warning(f"[VQA] Detection failed in human action: {e}")

        if scores.vqa_conf > 0.6:
            action = scores.detected_type
            is_anomaly = True
            reason = f"🚨 [VQA] {action} detected with confidence {scores.vqa_conf}."
        else:
            if scores.speed_val and scores.speed_val > 0.8:
                is_anomaly = True
                reason = f"🚨 [Physics] {action} detected with high speed Z-score {scores.speed_val}."

    elif action in ["segway"]:
        try:
            run_expert_physics(action, prev_path, frame_name, detector, 
                               VID_NAME, CROP_DIR, logger, scores)
        except:
            logger.warning(f"[Physics] Detection failed in human action: {e}")

        try:
            run_expert_vqa(action, prev_path, frame_name, appearance,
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
        logger.info(f"🚨 [Final Decision] {action} 判定异常: {reason}")
    else:
        logger.info(f"[Decision] {action} 判定正常: {reason}")
    result_dict = {
        "s_action": is_anomaly,
        "reason": reason,
        "action": action,

        # 优先传递当前找到的证据，如果没有则延续上一帧的证据（保持追踪链）
        "prev_evidence": scores.evidence if scores.evidence else (state.anchor_path if state.is_tracking else None),
        
        # 调试信息，方便 print 查看各路神仙的打分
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
    prev_evidence,       # 输入参数：初始证据路径
    max_fail_streak,
    global_state,
    rollback_frames=200,
):
    logger = get_logger(VID_NAME)
    current_path = img_path
    missed_frames = []
    fail_count = 0

    # === 🔥 修复点 1: 在这里初始化返回值 ===
    # 如果整个回溯过程都没有找到更好的证据，至少返回最开始传进来的那个
    last_confirmed_evidence = global_state.anchor_path if global_state.is_tracking else prev_evidence
    if last_confirmed_evidence and isinstance(last_confirmed_evidence, list) and len(last_confirmed_evidence)>1:
        pass
    if not global_state.is_tracking:
        if prev_evidence and os.path.exists(prev_evidence):
            global_state.initialize(prev_evidence)
            logger.info(f"🔄 [Rollback] Global state empty. Init from input: {os.path.basename(prev_evidence)}")
        else:
            # 尝试从磁盘恢复 (Disk Recovery)
            frame_name = img_path.split(".")[0][-3:]
            recovered_path = get_last_evidence(result_root, VID_NAME, frame_name, action)
            if recovered_path and isinstance(recovered_path, str) and os.path.exists(recovered_path):
                global_state.initialize(recovered_path)
                logger.info(f"📂 [Rollback] Recovered from disk: {os.path.basename(recovered_path)}")
    else:
        # 如果已经有锁定的目标，就继续用它，不管传入的 action 是不是变了 (ReID 优先于 Action Label)
        logger.info(f"🔄 [Rollback] Continuing with global anchor: {os.path.basename(global_state.anchor_path)}")

    for step in range(rollback_frames):
        # --- 1. 确定上一帧/下一帧路径 ---
        if direction == 'backward':
            prev_path = current_path if step == 0 else find_last_frame(current_path)
            symbol = "↩️"
        else:
            prev_path = current_path if step == 0 else find_next_frame(current_path)
            symbol = "↪️"

        if not prev_path:
            break

        # # --- 2. Memory 查重 ---
        # owner_key = None
        # for mem_key, mem_val in memory_manager.memory.items():
        #     if prev_path in mem_val.get("period", []):
        #         owner_key = mem_key
        #         break
        
        # if owner_key:
        #     if "_" in owner_key and owner_key.rsplit("_", 1)[1].isdigit():
        #         owner_prefix = owner_key.rsplit("_", 1)[0]
        #     else:
        #         owner_prefix = owner_key
            
        #     if owner_prefix == action:
        #         logger.info(f"{symbol} ♻️ Frame {prev_path} belongs to same class '{owner_key}'. Skipping detection.")
        #         current_path = prev_path
        #         fail_count = 0 
        #         continue

        logger.info(f"{symbol} step {step+1}: {prev_path.split('/')[-1]}({cur_action})")
        frame_name = prev_path.split(".")[0][-3:]
        if frame_name == '167':
            pass
        # --- 4. 调用 Eval (检测) ---
        result = eval_frame_for_action(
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
        # 检查动作类别变更
        new_action = result["action"]               
        if new_action != action:
            existing_keys = [k for k in memory_manager.memory.keys() if k.startswith(new_action)]
            cur_action = f"{new_action}_{len(existing_keys) + 1}"
            logger.info(f"🔀 Action changed: {action} -> {new_action}. New key: {cur_action}")
            action = new_action # 更新当前追踪的 action，确保后续 Prompt 正确
        
        # --- 5. 处理结果 ---
        if detect_flag:
            # logger.info(f"[判定异常] {action} confirmed in {frame_name}. ({result['reason']})")
            
            # 5.1 补回 missed frames
            if missed_frames:
                missed_frames.clear()
            # 5.2 写入 Memory
            if not isinstance(current_frame_evidence_list, list):
                current_frame_evidence_list = [current_frame_evidence_list]
            
            # 判断是否为“批量强制新建”模式
            # 如果列表 > 1，说明这几张图是同一次检测产生的 buffer，必须放进同一个新事件
            is_batch_mode = (len(current_frame_evidence_list) > 1)
            
            # 用于记录批量模式下生成的那个新 Key
            batch_created_key = None 

            if current_frame_evidence_list:
                for i, evidence in enumerate(current_frame_evidence_list):
                    
                    # === 核心逻辑控制 ===
                    if is_batch_mode and not cache_hit:
                        if i == 0:
                            # 列表第一个：负责开天辟地，强制新建
                            current_force = True
                            current_manual_key = None
                        else:
                            # 列表后续：必须跟随第一个，强行指定 key
                            current_force = False
                            current_manual_key = batch_created_key 
                    else:
                        # 单张图片模式：正常逻辑，不强制，不指定，走就近原则
                        # 注意：这里需要你传入外部原本的 force_new 变量（如果有的话，比如 cache_hit 取反）
                        # 假设外部有个变量叫 should_force_new (例如 not cache_hit)
                        current_force = False # 使用外部传入的默认 flag
                        current_manual_key = None

                    # === 路径替换逻辑 (保持不变) ===
                    temp_path = prev_path
                    if is_batch_mode:
                        try:
                            # 动态修正大图文件名里的帧号，使其与 evidence 对应
                            prev_frame_str = prev_path.split("/")[-1].split(".")[0]
                            cur_frame_str = evidence.split("/")[-1].split("_")[0]
                            temp_path = prev_path.replace(prev_frame_str, cur_frame_str)
                        except:
                            pass

                    # === 调用 Upload ===
                    cur_action, _, stop_flag, new_max_fail = memory_manager.upload(
                        img_name=temp_path,
                        evidence_path=evidence,
                        action=cur_action,
                        force_new=current_force,
                        manual_key=current_manual_key  # 传入指定 Key
                    )
                    
                    # === 锁定 Key ===
                    # 如果是批量模式的第一个元素，记录下刚才创建的 Key，给后面人用
                    if is_batch_mode and i == 0:
                        batch_created_key = cur_action                
                last_confirmed_evidence = current_frame_evidence_list[-1]
                
                if new_max_fail:
                    max_fail_streak = new_max_fail
            
            current_path = prev_path
            fail_count = 0
            
            if stop_flag:
                logger.info("🛑 Memory manager requested stop.")
                break
            
            continue
        
        else:
            # 未检测到
            fail_count += 1
            missed_frames.append(prev_path)
            current_path = prev_path 
            
            logger.info(f"❌ Miss streak: {fail_count}/{max_fail_streak}")
            
            if fail_count >= max_fail_streak:
                logger.info(f"🛑 Streak failed {max_fail_streak} times. Stopping rollback.")
                break

    # 返回最后一次确认有效的证据路径
    return last_confirmed_evidence