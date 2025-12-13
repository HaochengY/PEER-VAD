from utils import *
from groundingdino_api import *
import re
import itertools
from logger import get_logger
import traceback
import os
import re
import os
from logger import get_logger
from utils import save_bbox_crop


class ExpertScores:
    """评分卡：作为数据结构在专家之间传递"""
    def __init__(self):
        self.yolo_conf = 0.0
        self.vqa_conf = 0.0
        self.speed_val = 0.0
        self.is_static = False  
        self.evidence = None    
        self.detected_type = None


def check_obj_confidence_yolo(
    model,  # ✨ 改动1：直接传入加载好的 YOLO 模型实例，不要在函数里加载！
    image_path, 
    obj, 
    VID_NAME, 
    CROP_DIR, 
    device="cuda"
):
    logger = get_logger(VID_NAME)

    # 允许的类别映射
    # 根据 YOLOv8/v10 的 COCO 类别名进行映射
    obj_map = {
        "car": ["car", "truck", "bus", "motorcycle"],
        "cart": ["car", "truck"], # 有时 cart 被识别为 truck
        "motorcycle": ["motorcycle","bicycle"],
        "bicycle": ["bicycle"],
        "skateboard": ["skateboard"]
    }
    
    target_classes = obj_map.get(obj, [])
    if not target_classes:
        # 如果传入了未定义的 obj，记录日志并返回
        logger.warning(f"[YOLO] 暂不支持检测类别: {obj}")
        return 0.0, None

    # 推理
    # verbose=False 防止刷屏
    results = model(image_path, verbose=False, device=device)
    
    if len(results) == 0 or len(results[0].boxes) == 0:
        return 0.0, None

    r = results[0]
    boxes = r.boxes
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    names = r.names  # {0: 'person', 1: 'bicycle', ...}

    # 收集所有目标类别对应的结果
    candidate_boxes = []
    
    for conf, cid, box in zip(confs, cls_ids, boxes.xyxy):
        class_name = names[cid]
        if class_name in target_classes:
            candidate_boxes.append((float(conf), box, class_name))

    if candidate_boxes:
        # ⭐ 选择置信度最高的
        best_conf, best_box, best_name = max(candidate_boxes, key=lambda x: x[0])
        best_conf = round(best_conf, 4)

        logger.info(f"[YOLO] {os.path.basename(image_path)} -> found {best_name}, conf={best_conf}")

        # ⭐ 裁剪图片作为证据
            
        save_path = None
        if CROP_DIR:
            try:
                img = Image.open(image_path).convert("RGB")
                x1, y1, x2, y2 = map(int, best_box)
                
                # 增加一点 padding 防止截太紧
                w, h = img.size
                # --- 核心修改逻辑 ---
                # 判断是否为滑板类载具
                # 如果是滑板，bbox通常很矮，需要大幅向上延伸以包含人体
                if best_name in ["skateboard"]:
                    box_h = y2 - y1
                    # 策略：向上扩展 bbox 高度的 3~4 倍
                    # 例如滑板高 20px，人高可能 160px，向上扩 80-100px 能盖住大部分腿和躯干
                    extension_up = int(box_h * 4.0) 
                    
                    # 更新 y1 (注意不要小于0)
                    y1 = max(0, y1 - extension_up)
                    
                    # 左右 padding 也可以稍微大一点，防止人的手臂伸出范围
                    pad = 20
                else:
                    # 普通物体 (如 person, car) 使用默认 padding
                    pad = 10

                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w, x2 + pad)
                y2 = min(h, y2 + pad)
                
                crop = img.crop((x1, y1, x2, y2))
                
                save_dir = os.path.join(CROP_DIR, "cache") # 统一放到 cache 子目录
                os.makedirs(save_dir, exist_ok=True)
                
                filename = os.path.basename(image_path).replace(".jpg", f"_{best_name}_{best_conf:.2f}_yolo.jpg")
                save_path = os.path.join(save_dir, filename)
                
                if not os.path.exists(save_path):
                    crop.save(save_path)
                    logger.info(f"[YOLO] Saved crop: {save_path}")
                else:
                    logger.info(f"[YOLO] Crop exists: {save_path}")
                    
            except Exception as e:
                logger.error(f"[YOLO] Crop failed: {e}")

        return best_conf, save_path
    logger.info(f"[YOLO] Nothing detected!")
    return 0.0, None




import os

# 假设 save_bbox_crop 和 get_logger 已经在外部定义或引入
# from your_module import save_bbox_crop, get_logger

def check_car_speed(dataset, vid_name, CROP_DIR, image_path, speed_dict, action='car', original_image_path=None):
    """
    检查车辆是否静止，并在检测到移动（异常）时裁剪图片。
    
    Args:
        vid_name: 视频名称
        CROP_DIR: 裁剪保存根目录
        image_path: 字典中的 key 对应的图片名或路径 (例如 "089.jpg" 或 full path)
        speed_dict: 速度字典
        action: 'car' 或 'bicycle'
        original_image_path: 用于裁剪的原始大图路径
        
    Returns:
        is_stationary (bool): True 表示静止(安全), False 表示移动(异常)
        car_speed (float): 速度 Z-score
        save_path (str): 裁剪图片的路径 (如果是静止或未裁剪则为 None)
    """
    logger = get_logger(vid_name)
    if dataset == 'shanghaitech':
        car_ts = 0.5
    elif dataset == 'Ped2':
        car_ts = 0.0
    # 阈值设置：自行车阈值低一点，汽车高一点
    ts = 0.0 if action == 'bicycle' else car_ts
    
    # 1. 准备文件名和 Frame Name
    # image_path 可能是 "/path/to/089.jpg"，我们需要 "089.jpg" 和 "089"
    basename = os.path.basename(image_path)
    frame_name = basename.split('.')[0] # 用于生成保存文件名，如 "089"
    
    # 构造查询字典的 Key (需与字典生成逻辑一致)
    dict_key = f"{vid_name}_{basename}"
    
    # 2. 获取该帧数据
    frame_data = speed_dict.get(dict_key, {})
    
    # 3. 检查所有车辆类型，找出最大速度及其对应的 BBox
    vehicle_types = [action] # 如果需要兼容 truck 等，可以在这里扩展 list
    
    max_zscore = -999.0
    best_bbox = None
    found_any = False

    for v_type in vehicle_types:
        if v_type in frame_data:
            z = frame_data[v_type].get('zscore', None)
            bbox = frame_data[v_type].get('bbox', None)
            
            # 记录最大速度和对应的 bbox
            if z is not None and z > max_zscore:
                max_zscore = z
                best_bbox = bbox
                found_any = True
    
    # 4. 数据判定逻辑
    save_path = None
    
    # 情况 A: 字典里没数据 -> 默认为静止 (0.0)
    if not found_any:
        if dataset == 'shanghaitech':
            car_speed = 0.0 
            logger.info(f"[Speed] 未找到 {dict_key} 的速度数据，默认为 0.0")
            return True, car_speed, None

        elif dataset == 'Ped2':
            car_speed = 0.1
            logger.info(f"[Speed] 未找到 {dict_key} 的速度数据，默认为 0.1")
            return False, car_speed, None

    # 情况 B: 有数据
    else:
        car_speed = max_zscore
        
        # 判定是否静止
        is_stationary = car_speed < ts
        
        if is_stationary:
            # 🔵 静止 (Safe) -> 不裁剪
            logger.info(f"[Car Speed] {action} 速度 {car_speed:.4f} < {ts} -> 🔵 静止")
            return True, car_speed, None
        else:
            # 🔴 移动 (Anomaly) -> 执行裁剪逻辑
            logger.info(f"[Car Speed] {action} 速度 {car_speed:.4f} >= {ts} -> 🔴 移动 (异常)")
            
            if CROP_DIR and best_bbox is not None:
                try:
                    save_dir = os.path.join(CROP_DIR, "cache")
                    os.makedirs(save_dir, exist_ok=True)
                    
                    # 构造保存路径
                    save_filename = f"{frame_name}_optical_{action}.jpg"
                    current_save_path = os.path.join(save_dir, save_filename)
                    
                    # 路径回退逻辑
                    if not original_image_path:
                        # ⚠️ 建议根据实际环境配置，避免硬编码
                        # 这里为了兼容你的旧代码逻辑保留
                        original_image_path = f"/data1/yhc/dataset/shanghaitech/testing/frames/{vid_name}/{basename}"
                    
                    if os.path.exists(original_image_path):
                        # 调用外部裁剪函数
                        save_bbox_crop(original_image_path, best_bbox, label=action, save_path=current_save_path)
                        logger.info(f"⚡ 异常车辆裁剪已保存: {current_save_path}")
                        save_path = current_save_path
                    else:
                        logger.warning(f"原始图片不存在，无法裁剪: {original_image_path}")
                        
                except Exception as e:
                    logger.error(f"裁剪车辆图片失败: {e}")

            return False, car_speed, save_path



def check_speed(vid_name, CROP_DIR, frame_name, label, speed_dict, original_image_path=None):
    """
    检查特定类别（如 person）的速度 Z-Score 是否异常。
    """
    logger = get_logger(vid_name)

    # 1. 构造 Key (确保和 JSON 里的 key 格式一致)
    # 假设 frame_name 是 "001"，需要转成 "01_0014_001.jpg"
    # 或者假设传入的 frame_name 已经是 "001"，需拼接 vid_name
    key_name = f"{vid_name}_{frame_name}.jpg"

    # 2. 安全读取字典
    # 结构: speed_dict[filename][label]['zscore']
    try:
        frame_data = speed_dict.get(key_name, {})
        obj_data = frame_data.get(label, {})
        
        speed = obj_data.get("zscore")
        bbox = obj_data.get("bbox")
    except Exception as e:
        logger.warning(f"[People check_speed] 读取数据失败: {e}")
        speed = None
        bbox = None

    # 3. 判定逻辑
    if bbox is not None and speed is not None:
        logger.info(f"[People check_speed] {label} in {key_name} Z-score: {speed:.4f}")
        
        if speed >= 0.8:
            # 只有当确实需要保存证据时，才去构建路径和保存
            if CROP_DIR:
                save_dir = os.path.join(CROP_DIR, "cache")
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"{frame_name}_optical_{label}.jpg")
                
                # 优先使用传入的路径，如果没有则回退到硬编码 (不推荐)
                if not original_image_path:
                    # ⚠️ 建议这里改为动态拼接，不要写死 /data1/...
                    original_image_path = f"/data1/yhc/dataset/shanghaitech/testing/frames/{vid_name}/{frame_name}.jpg"
                
                if os.path.exists(original_image_path):
                    save_bbox_crop(original_image_path, bbox, label=label, save_path=save_path)
                    logger.info(f"⚡ 检测到异常速度，裁剪已保存: {save_path}")
                    return speed, save_path
                else:
                    logger.warning(f"原始图片不存在: {original_image_path}")
            
            return speed, None
        else:
            logger.info(f"[People check_speed] 速度正常 ({speed:.4f} < 0.8)")
            return speed, None

    else:
        pass
        return None, None



# --- 专家 A: YOLO (存在性检测) ---
def run_expert_yolo(action, prev_path, detector, VID_NAME, CROP_DIR, logger, scores):
    if action not in ["car", "bicycle", "motorcycle", "cart", "skateboard"]:
        return
    try:
        yolo_conf, yolo_evidence = check_obj_confidence_yolo(
            model=detector.yolo_model, image_path=prev_path, obj=action,
            VID_NAME=VID_NAME, CROP_DIR=CROP_DIR, device="cuda"
        )
        if yolo_conf:
            scores.yolo_conf = float(yolo_conf)
            if yolo_evidence:
                scores.evidence = yolo_evidence
    except Exception as e:
        logger.warning(f"[YOLO] Failed: {e}")

# --- 专家 B: VQA/Grounding (语义理解) ---
def run_expert_vqa(dataset, action, prev_path, frame_name, appearance, detector, state, VID_NAME, CROP_DIR, STATS, logger, scores):
    check_optical = False
    check_yolo = False

    if scores.speed_val > 0 and scores.evidence and 'optical' in scores.evidence:
        check_optical = True
    if scores.yolo_conf > 0.3 and action == 'skateboard':
        check_yolo = True


    try:
        grounding_prompts = ["people"]
        if action == "cart":
            grounding_prompts.append("cart")
        elif action == 'segway':
            grounding_prompts.append("segway")
        # elif action == 'bicycle':
        #     grounding_prompts.append("bicycle")
        else:
            pass
        max_vqa_score = 0.0
        best_evidence_list = None
        is_found_any = False
        # 1. 生成截图
        for grounding_prompt in grounding_prompts:
            run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, 
                        frame_name=frame_name, qs=grounding_prompt, appearance=appearance)
            
            # 2. 映射内部类型 (跑跳打 -> posture)
            check_type = "posture" if action in ["running", "jumping", "fighting"] else action
            if action in ["car", "motorcycle"]:
                check_type = "vehicle" 

            frame_evidence_dir = os.path.join(CROP_DIR, appearance)

            # 3. 识别
            found, _, new_ev_list, score, detected_type = detector.process_frame(dataset,
                frame_evidence_dir=frame_evidence_dir, img_name=frame_name,
                check_type=check_type, state=state, grounding_prompt=grounding_prompt, check_optical=check_optical, check_yolo=check_yolo
            )
            if score > max_vqa_score:
                max_vqa_score = score
                best_evidence_list = new_ev_list
                is_found_any = found
                # 可选：打印每个 prompt 的详细得分，方便调试
                logger.info(f"   -> Prompt '{grounding_prompt}' score: {score:.4f} (New Max)")
        # 2. 循环结束后，将最大值赋值给 scores 对象
        scores.vqa_conf = float(max_vqa_score) if best_evidence_list else 0
        scores.real_vqa_conf = float(max_vqa_score)

        scores.detected_type = detected_type

        if is_found_any and best_evidence_list:
            scores.evidence = best_evidence_list
            logger.info(f"[VQA] {detected_type} detected with MAX confidence {max_vqa_score:.4f}")
    except Exception as e:
        logger.error(f"[VQA] Failed: {e}")

# --- 专家 C: Physics (速度与静止) ---
def run_expert_physics(dataset, action, prev_path, frame_name, detector, VID_NAME, CROP_DIR, logger, scores):
    # 车辆查静止
    if action in ["vehicle", "car", "truck", "motorcycle", "bicycle"]:
        action = 'bicycle' if action == 'bicycle' else 'vehicle'
        is_static, speed_val, speed_car_ev = check_car_speed(dataset, VID_NAME, CROP_DIR, prev_path, detector.speed_dict, action)
        scores.is_static = is_static
        if is_static:
            logger.info(f"[Physics] {action} is STATIC.")
        scores.speed_val = float(speed_val)
        if speed_car_ev:
            scores.evidence = speed_car_ev

    # 人查速度
    elif action in ["segway", "posture", "running", "fighting", "jumping"]:
        speed_val, speed_ev = check_speed(
            VID_NAME, CROP_DIR, frame_name, label='person', 
            speed_dict=detector.speed_dict, original_image_path=prev_path
        )
        if speed_val is not None:
            scores.speed_val = float(speed_val)
            if not scores.evidence and speed_ev:
                scores.evidence = speed_ev