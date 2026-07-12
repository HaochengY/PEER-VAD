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
    if action in ("posture","running", "jogging", "run", "lying", "jumping"):
        return "posture"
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
    dataset,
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
    prev_evidence,       # 输入参数：初始证据路径
    max_fail_streak,
    global_state,
    rollback_frames=200,
):
    """
    基于锚点 (Anchor-based) 的回溯/前溯逻辑。
    维护一个 cur_anchor_key，除非断连或强制新建，否则所有帧都尝试归入该锚点。
    """
    logger = get_logger(VID_NAME)
    current_path = img_path
    missed_frames = []
    
    # === 初始化锚点 Key ===
    # 如果外部传入的 cur_action 是有效的（已存在于 Memory），则作为初始锚点。
    # 否则置为 None，由后续逻辑负责在第一帧检测成功时新建。
    cur_anchor_key = cur_action if (cur_action and cur_action in memory_manager.memory) else None
    
    fail_count = 0

    # === 全局状态初始化与恢复 ===
    # 1. 尝试从 global_state 获取最后确认的证据
    last_confirmed_evidence = global_state.anchor_path if global_state.is_tracking else prev_evidence
    
    # 2. 如果 global_state 为空，尝试从 prev_evidence 初始化
    if not global_state.is_tracking:
        if prev_evidence and isinstance(prev_evidence, str) and os.path.exists(prev_evidence):
            global_state.initialize(prev_evidence)
            logger.info(f"🔄 [Rollback] Global state empty. Init from input: {os.path.basename(prev_evidence)}")
        else:
            # 3. 尝试从磁盘恢复 (Disk Recovery)
            try:
                frame_name_code = img_path.split("/")[-1].split(".")[0] # 假设文件名类似 089.jpg
                recovered_path = get_last_evidence(result_root, VID_NAME, frame_name_code, action)
                if recovered_path and isinstance(recovered_path, str) and os.path.exists(recovered_path):
                    global_state.initialize(recovered_path)
                    logger.info(f"📂 [Rollback] Recovered from disk: {os.path.basename(recovered_path)}")
            except Exception as e:
                logger.warning(f"⚠️ Disk recovery failed: {e}")
    else:
        logger.info(f"🔄 [Rollback] Continuing with global anchor: {os.path.basename(global_state.anchor_path)}")

    # === 主循环 ===
    for step in range(rollback_frames):
        # ---------------------------------------------------------
        # 1. 确定上一帧/下一帧路径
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

        # 获取帧名用于日志和检测
        frame_name = prev_path.split("/")[-1].split(".")[0]
        # logger.info(f"{symbol} step {step+1}: {frame_name} (Anchor: {cur_anchor_key})")

        # ---------------------------------------------------------
        # 2. 调用 Eval (检测当前帧)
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
        # 3. 动作变更处理 (Action Change)
        # ---------------------------------------------------------
        if new_action != action:
            logger.info(f"🔀 Action changed: {action} -> {new_action}. Resetting anchor.")
            action = new_action
            # 动作变了，旧锚点失效，必须置空以触发新建
            # cur_anchor_key = None 

        # ---------------------------------------------------------
        # 4. 检测成功处理 (Hit)
        # ---------------------------------------------------------
        # 4. 检测成功处理
        if detect_flag:
            if missed_frames: missed_frames.clear()
            
            # 兼容单图和多图 (Batch)
            if not isinstance(current_frame_evidence_list, list):
                current_frame_evidence_list = [current_frame_evidence_list]

            # 遍历证据
            for i, evidence in enumerate(current_frame_evidence_list):
                
                # --- A. 决定传给 upload 的参数 ---
                
                # 默认情况：尝试合并到当前锚点
                target_preferred_key = cur_anchor_key
                target_force_new = False
                
                # 特殊情况：Batch 列表中的第 2、3...个元素 (i > 0)
                # 必须跟随第 0 个元素刚才生成的锚点，且不能强制新建
                if i > 0:
                    target_preferred_key = cur_anchor_key # 使用刚刚更新过的 anchor
                    target_force_new = False
                else:
                    # 对于第 0 个元素 (或者单图)：
                    # 如果手里没有锚点 (None) 且没命中缓存，说明是全新开始，建议 MemoryManager 新建。
                    # 但 MemoryManager 的 CASE 1 会自动处理 None，所以这里 force_new=False 即可。
                    # 只有一种情况可能需要 force_new=True：比如外部显式重置信号（这里暂无）。
                    # 所以只需把 cur_anchor_key (可能是 None) 传进去即可。
                    pass
                
                # 路径修正逻辑 (保持不变)
                temp_path = prev_path
                try:
                    if isinstance(evidence, str):
                        prev_frame_str = prev_path.split("/")[-1].split(".")[0]
                        cur_frame_str = evidence.split("/")[-1].split("_")[0]
                        if prev_frame_str != cur_frame_str:
                             temp_path = prev_path.replace(prev_frame_str, cur_frame_str)
                except: pass

                # --- B. 调用 Upload (核心) ---

                actual_key, stop_flag, _, status = memory_manager.upload(
                    img_name=temp_path,
                    evidence_path=evidence,
                    action=action,
                    preferred_key=target_preferred_key, # 把我们想要的告诉它
                    force_new=target_force_new
                )
                
                # --- C. 根据 Upload 的结果更新锚点 ---
                # 无论 status 是 MERGED, NEW_NO_ANCHOR 还是 NEW_TOLERANCE，
                # actual_key 都是这一帧最终的归宿。
                # 我们无脑更新锚点，确保下一帧（或循环下一次）能接上。
                
                if cur_anchor_key != actual_key:
                    # 如果发生变化，记录日志 (可选)
                    # logger.info(f"⚓ Anchor Update: {cur_anchor_key} -> {actual_key} [{status}]")
                    cur_anchor_key = actual_key
                
                if stop_flag:
                    pass

            # 更新状态
            if current_frame_evidence_list:
                last_confirmed_evidence = current_frame_evidence_list[-1]
            
            fail_count = 0
            current_path = prev_path
            continue

        # 5. 检测失败处理
        else:
            fail_count += 1
            missed_frames.append(prev_path)
            current_path = prev_path
            
            logger.info(f"❌ Miss streak: {fail_count}/{max_fail_streak}")
            
            if fail_count >= max_fail_streak:
                logger.info(f"🛑 Streak failed. Stopping.")
                break
            
            # 注意：这里不需要把 cur_anchor_key 置为 None。
            # 我们保留它，期望下一帧能检测到并接上 (MERGED)。
            # 如果断太久，upload 内部逻辑会由 CASE 4 (NEW_TOLERANCE) 处理。

    return last_confirmed_evidence