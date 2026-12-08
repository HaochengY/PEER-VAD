from paths import DATA_ROOT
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
    """Scorecard passed between experts as a data structure."""
    def __init__(self):
        self.yolo_conf = 0.0
        self.vqa_conf = 0.0
        self.speed_val = 0.0
        self.is_static = False  
        self.evidence = None    
        self.detected_type = None


def check_obj_confidence_yolo(
    model,  # ✨ Pass an already loaded YOLO model instance; do not load it inside this function.
    image_path, 
    obj, 
    VID_NAME, 
    CROP_DIR, 
    device="cuda"
):
    logger = get_logger(VID_NAME)

    # Supported class mappings.
    # Map to the COCO class names used by YOLOv8/v10.
    obj_map = {
        "car": ["car", "truck", "bus", "motorcycle"],
        "cart": ["car", "truck"], # A cart is sometimes recognized as a truck.
        "motorcycle": ["motorcycle","bicycle"],
        "bicycle": ["bicycle"],
        "skateboard": ["skateboard"]
    }
    
    target_classes = obj_map.get(obj, [])
    if not target_classes:
        # Log and return if obj is not defined in the mapping.
        logger.warning(f"[YOLO] Unsupported detection class: {obj}")
        return 0.0, None

    # Inference.
    # verbose=False suppresses excessive output.
    results = model(image_path, verbose=False, device=device)
    
    if len(results) == 0 or len(results[0].boxes) == 0:
        return 0.0, None

    r = results[0]
    boxes = r.boxes
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    names = r.names  # {0: 'person', 1: 'bicycle', ...}

    # Collect results for all target classes.
    candidate_boxes = []
    
    for conf, cid, box in zip(confs, cls_ids, boxes.xyxy):
        class_name = names[cid]
        if class_name in target_classes:
            candidate_boxes.append((float(conf), box, class_name))

    if candidate_boxes:
        # ⭐ Select the result with the highest confidence.
        best_conf, best_box, best_name = max(candidate_boxes, key=lambda x: x[0])
        best_conf = round(best_conf, 4)

        logger.info(f"[YOLO] {os.path.basename(image_path)} -> found {best_name}, conf={best_conf}")

        # ⭐ Crop the image as evidence.
            
        save_path = None
        if CROP_DIR:
            try:
                img = Image.open(image_path).convert("RGB")
                x1, y1, x2, y2 = map(int, best_box)
                
                # Add padding to avoid cropping too tightly.
                w, h = img.size
                # --- Updated crop logic ---
                # Check whether this is a skateboard-type vehicle.
                # A skateboard bounding box is usually short; extend it upward substantially to include the rider.
                if best_name in ["skateboard"]:
                    box_h = y2 - y1
                    # Strategy: extend upward by 3-4 times the bounding-box height.
                    # For a 20 px skateboard and a roughly 160 px person, extending 80-100 px upward covers most of the legs and torso.
                    extension_up = int(box_h * 4.0) 
                    
                    # Update y1 without going below zero.
                    y1 = max(0, y1 - extension_up)
                    
                    # Increase horizontal padding slightly to include outstretched arms.
                    pad = 20
                else:
                    # Use default padding for ordinary objects such as person and car.
                    pad = 10

                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w, x2 + pad)
                y2 = min(h, y2 + pad)
                
                crop = img.crop((x1, y1, x2, y2))
                
                save_dir = os.path.join(CROP_DIR, "cache") # Store all crops in the cache subdirectory.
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

# Assume save_bbox_crop and get_logger are defined or imported externally.
# from your_module import save_bbox_crop, get_logger

def check_car_speed(dataset, vid_name, CROP_DIR, image_path, speed_dict, action='car', original_image_path=None):
    """
    Check whether a vehicle is stationary and crop the image when movement (an anomaly) is detected.
    
    Args:
        vid_name: Video name.
        CROP_DIR: Root directory for saved crops.
        image_path: Image filename or path corresponding to a dictionary key (for example "089.jpg" or a full path).
        speed_dict: Speed dictionary.
        action: 'car' or 'bicycle'.
        original_image_path: Path to the full original image used for cropping.
        
    Returns:
        is_stationary (bool): True for stationary (safe); False for moving (anomalous).
        car_speed (float): Speed Z-score.
        save_path (str): Path to the crop, or None if stationary or no crop was created.
    """
    logger = get_logger(vid_name)
    if dataset == 'shanghaitech':
        car_ts = 0.5
    elif dataset == 'Ped2':
        car_ts = 0.0
    # Thresholds: use a lower threshold for bicycles and a higher one for cars.
    ts = 0.0 if action == 'bicycle' else car_ts
    
    # 1. Prepare the filename and frame name.
    # For image_path "/path/to/089.jpg", extract "089.jpg" and "089".
    basename = os.path.basename(image_path)
    frame_name = basename.split('.')[0] # Used to generate the output filename, for example "089".
    
    # Build the lookup key consistently with dictionary generation.
    dict_key = f"{vid_name}_{basename}"
    
    # 2. Retrieve data for this frame.
    frame_data = speed_dict.get(dict_key, {})
    
    # 3. Check all vehicle types for the maximum speed and its bounding box.
    vehicle_types = [action] # Extend this list to support truck and other classes if needed.
    
    max_zscore = -999.0
    best_bbox = None
    found_any = False

    for v_type in vehicle_types:
        if v_type in frame_data:
            z = frame_data[v_type].get('zscore', None)
            bbox = frame_data[v_type].get('bbox', None)
            
            # Record the maximum speed and its bounding box.
            if z is not None and z > max_zscore:
                max_zscore = z
                best_bbox = bbox
                found_any = True
    
    # 4. Evaluate the data.
    save_path = None
    
    # Case A: No dictionary data -> default to stationary (0.0).
    if not found_any:
        if dataset == 'shanghaitech':
            car_speed = 0.0 
            logger.info(f"[Speed] No speed data for {dict_key}; defaulting to 0.0")
            return True, car_speed, None

        elif dataset == 'Ped2':
            car_speed = 0.1
            logger.info(f"[Speed] No speed data for {dict_key}; defaulting to 0.1")
            return False, car_speed, None

    # Case B: Data is available.
    else:
        car_speed = max_zscore
        
        # Determine whether the vehicle is stationary.
        is_stationary = car_speed < ts
        
        if is_stationary:
            # 🔵 Stationary (safe) -> do not crop.
            logger.info(f"[Car Speed] {action} speed {car_speed:.4f} < {ts} -> 🔵 Stationary")
            return True, car_speed, None
        else:
            # 🔴 Moving (anomalous) -> crop the image.
            logger.info(f"[Car Speed] {action} speed {car_speed:.4f} >= {ts} -> 🔴 Moving (anomalous)")
            
            if CROP_DIR and best_bbox is not None:
                try:
                    save_dir = os.path.join(CROP_DIR, "cache")
                    os.makedirs(save_dir, exist_ok=True)
                    
                    # Build the output path.
                    save_filename = f"{frame_name}_optical_{action}.jpg"
                    current_save_path = os.path.join(save_dir, save_filename)
                    
                    # Fallback path logic.
                    if not original_image_path:
                        # ⚠️ Configure this for the actual environment rather than hard-coding it.
                        # Retained for compatibility with the previous code.
                        original_image_path = f"{DATA_ROOT}/shanghaitech/testing/frames/{vid_name}/{basename}"
                    
                    if os.path.exists(original_image_path):
                        # Call the external crop function.
                        save_bbox_crop(original_image_path, best_bbox, label=action, save_path=current_save_path)
                        logger.info(f"⚡ Saved anomalous vehicle crop: {current_save_path}")
                        save_path = current_save_path
                    else:
                        logger.warning(f"Original image does not exist; cannot crop: {original_image_path}")
                        
                except Exception as e:
                    logger.error(f"Failed to crop the vehicle image: {e}")

            return False, car_speed, save_path



def check_speed(vid_name, CROP_DIR, frame_name, label, speed_dict, original_image_path=None):
    """
    Check whether the speed Z-score is anomalous for a specific class, such as person.
    """
    logger = get_logger(vid_name)

    # 1. Build the key using the same format as the JSON keys.
    # For frame_name "001", the required key is "01_0014_001.jpg".
    # If the supplied frame_name is already "001", prepend vid_name.
    key_name = f"{vid_name}_{frame_name}.jpg"

    # 2. Read the dictionary safely.
    # Structure: speed_dict[filename][label]['zscore']
    try:
        frame_data = speed_dict.get(key_name, {})
        obj_data = frame_data.get(label, {})
        
        speed = obj_data.get("zscore")
        bbox = obj_data.get("bbox")
    except Exception as e:
        logger.warning(f"[People check_speed] Failed to read data: {e}")
        speed = None
        bbox = None

    # 3. Evaluate the speed.
    if bbox is not None and speed is not None:
        logger.info(f"[People check_speed] {label} in {key_name} Z-score: {speed:.4f}")
        
        if speed >= 0.8:
            # Build the path and save only when evidence is needed.
            if CROP_DIR:
                save_dir = os.path.join(CROP_DIR, "cache")
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"{frame_name}_optical_{label}.jpg")
                
                # Prefer the supplied path; otherwise use the hard-coded fallback (not recommended).
                if not original_image_path:
                    # ⚠️ Prefer constructing this path dynamically rather than hard-coding /path/to/your/datasets/...
                    original_image_path = f"{DATA_ROOT}/shanghaitech/testing/frames/{vid_name}/{frame_name}.jpg"
                
                if os.path.exists(original_image_path):
                    save_bbox_crop(original_image_path, bbox, label=label, save_path=save_path)
                    logger.info(f"⚡ Anomalous speed detected; saved crop: {save_path}")
                    return speed, save_path
                else:
                    logger.warning(f"Original image does not exist: {original_image_path}")
            
            return speed, None
        else:
            logger.info(f"[People check_speed] Normal speed ({speed:.4f} < 0.8)")
            return speed, None

    else:
        pass
        return None, None



# --- Expert A: YOLO (object presence detection) ---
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

# --- Expert B: VQA/Grounding (semantic understanding) ---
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
        # 1. Generate crops.
        for grounding_prompt in grounding_prompts:
            run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, 
                        frame_name=frame_name, qs=grounding_prompt, appearance=appearance)
            
            # 2. Map internal action types (running/jumping/fighting -> posture).
            check_type = "posture" if action in ["running", "jumping", "fighting"] else action
            if action in ["car", "motorcycle"]:
                check_type = "vehicle" 

            frame_evidence_dir = os.path.join(CROP_DIR, appearance)

            # 3. Recognize the action.
            found, _, new_ev_list, score, detected_type = detector.process_frame(dataset,
                frame_evidence_dir=frame_evidence_dir, img_name=frame_name,
                check_type=check_type, state=state, grounding_prompt=grounding_prompt, check_optical=check_optical, check_yolo=check_yolo
            )
            if score > max_vqa_score:
                max_vqa_score = score
                best_evidence_list = new_ev_list
                is_found_any = found
                # Optionally print each prompt score for debugging.
                logger.info(f"   -> Prompt '{grounding_prompt}' score: {score:.4f} (New Max)")
        # 2. After the loop, assign the maximum value to the scores object.
        scores.vqa_conf = float(max_vqa_score) if best_evidence_list else 0
        scores.real_vqa_conf = float(max_vqa_score)

        scores.detected_type = detected_type

        if is_found_any and best_evidence_list:
            scores.evidence = best_evidence_list
            logger.info(f"[VQA] {detected_type} detected with MAX confidence {max_vqa_score:.4f}")
    except Exception as e:
        logger.error(f"[VQA] Failed: {e}")

# --- Expert C: Physics (speed and stationarity) ---
def run_expert_physics(dataset, action, prev_path, frame_name, detector, VID_NAME, CROP_DIR, logger, scores):
    # Check vehicles for stationarity.
    if action in ["vehicle", "car", "truck", "motorcycle", "bicycle"]:
        action = 'bicycle' if action == 'bicycle' else 'vehicle'
        is_static, speed_val, speed_car_ev = check_car_speed(dataset, VID_NAME, CROP_DIR, prev_path, detector.speed_dict, action)
        scores.is_static = is_static
        if is_static:
            logger.info(f"[Physics] {action} is STATIC.")
        scores.speed_val = float(speed_val)
        if speed_car_ev:
            scores.evidence = speed_car_ev

    # Check people for speed.
    elif action in ["segway", "posture", "running", "fighting", "jumping"]:
        speed_val, speed_ev = check_speed(
            VID_NAME, CROP_DIR, frame_name, label='person', 
            speed_dict=detector.speed_dict, original_image_path=prev_path
        )
        if speed_val is not None:
            scores.speed_val = float(speed_val)
            if not scores.evidence and speed_ev:
                scores.evidence = speed_ev