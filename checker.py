from paths import DATA_ROOT, WORK_ROOT, YOLO_V8_WEIGHTS
import json
import glob
from logger import get_logger
import os
from qwen_api import *
from ultralytics import YOLO
from utils import save_bbox_crop



SPEED_DICT = json.load(open(f"{WORK_ROOT}/test_speed_error.json"))

def compare_two_faces(VID_NAME, STATA, model, tokenizer, processor, img1_path, img2_path,
                      lang="en", resize_to=(512, 512)):
    """
    Resize both images to the same dimensions, concatenate them, and ask the model whether they show the same person.

    Args:
        resize_to (tuple[int,int]): Shared image dimensions, e.g. (512,512)
    """
    # --- Load the images and resize them to the same dimensions ---
    logger = get_logger(VID_NAME)
    if not os.path.exists(img1_path):
        print(f"❌ File not found: {img1_path}")
        return 0
    if not os.path.exists(img2_path):
        print(f"❌ File not found: {img2_path}")
        return 0
    base_dir = os.path.dirname(os.path.dirname(img1_path))  # The crop/01_0055 directory
    save_dir = os.path.join(base_dir, "similarity")
    os.makedirs(save_dir, exist_ok=True)
    img1 = Image.open(img1_path).convert("RGB").resize(resize_to)
    img2 = Image.open(img2_path).convert("RGB").resize(resize_to)
    question = "Please carefully compare whether these two people depict the **same person**. According to the color of their shirt or pants."
    img1_name = os.path.splitext(os.path.basename(img1_path))[0]
    img2_name = os.path.splitext(os.path.basename(img2_path))[0]
    save_name = f"{img1_name}_vs_{img2_name}.jpg"
    save_path = os.path.join(save_dir, save_name)

    save_json_path = os.path.join(base_dir, "similarity_cache.json")

    # ✅ Ensure the directory exists, rather than creating a file
    # os.makedirs(os.path.dirname(save_json_path), exist_ok=True)

    # ✅ Initialize an empty dictionary if the file does not exist
    if os.path.exists(save_json_path):
        with open(save_json_path, "r") as f:
            cache = json.load(f)
    else:
        cache = {}
    pic_path = save_json_path.replace("similarity_cache.json", "similarity")
    pic_path = f"{pic_path}/{save_name}"
    if save_name in cache:
        similarity = cache[save_name]['similarity']
        logger.info(f"[compare faces] Read {pic_path} from cache; similarity={similarity}")
        # logger.debug(f"[compare faces]{os.path.basename(img1_path)} vs {os.path.basename(img2_path)} → confidence={similarity:.3f}")
        
        return similarity

    else:
        # New values or other logic can be added here
        # --- Concatenate the images ---
        w, h = resize_to
        concat = Image.new("RGB", (w * 2, h))
        concat.paste(img1, (0, 0))
        concat.paste(img2, (w, 0))

        # --- Save temporarily ---
        # tmp_path = "/path/to/your/peer_vad_workspace/debug_exp/concat_pair.jpg"
        concat.save(save_path)

        # --- Query the model ---
        result = yes_no_probability_and_answer(
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            image_path=save_path,
            question=question,
            STATS=STATA,
            lang=lang
        )

        confidence = float(result.get("Yes", 0))
        logger.debug(f"[compare faces]{os.path.basename(img1_path)} vs {os.path.basename(img2_path)} → confidence={confidence:.3f}")
        logger.info(f"concat img at {save_path} with similarity {confidence}")
        cache[save_name] = {"path":save_path,
                            "similarity": confidence,
                            "generated_time": str(datetime.now())}
        with open(save_json_path, "w") as f:
            json.dump(
                cache,
                f,
                indent=2
            )
    return confidence

def check_cart(model, tokenizer, processor, img_path, VID_NAME, STATS, score):
    """
    Run VQA on a crop to check for a person walking with a trolley or cart.
    Return the confidence and matched behavior, reusing a supplied cached score.
    """
    logger = get_logger(VID_NAME)
    confidence = 0.0
    similarity = 1
    if score is not None:
        return score, None
    for post in ['walking with a trolley or cart']:
        question = f"Is the person in this image {post}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
        confidence = float(result['Yes'])

        logger.info(f"[check_cart] Confidence of abnormalin {img_path} is {confidence}(with similarity {similarity})")

        # logger.info(f"[check_{post}] Confidence of finding runner in {img_path} is {confidence}")
        if confidence > 0.6:
            return confidence, post
    return confidence, None


def check_posture(model, tokenizer, processor, img_path, VID_NAME, STATS, prev_evidence, score):
    """
    Run VQA on a crop to check the candidate anomalous postures.
    Return the anomaly confidence values, reusing a supplied cached score.
    """
    # if img_path == '/path/to/your/peer_vad_workspace/GroundingDINOresult/crop/08_0078/anomaly/068_1.jpg':
    #     pass
    logger = get_logger(VID_NAME)
    low_similarity = False
    if prev_evidence:
        similarity = compare_two_faces(VID_NAME, STATS, model, tokenizer, processor, img_path, prev_evidence)
        if similarity < 0.6:
            logger.info(f"[check_skateboard]Low similarity")
            low_similarity = True
            # return 0, 0
    if score is not None:
        return score, score
    for post in ['fighting', 'jumping', 'kicking', 'falling', 'squatting']:
        question = f"Is the person in this image {post}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
        confidence = float(result['Yes'])
        logger.info(f"[check_{post}] Confidence of abnormalin {img_path} is {confidence}")

        if confidence > 0.6:
            return confidence, confidence
    return 0, confidence

def check_bicycle(model, tokenizer, processor, img_path, VID_NAME, STATS, score):
    """
    Run VQA on a crop to check for a person riding a bicycle.
    Return the Yes probability, or the supplied cached score.
    """
    logger = get_logger(VID_NAME)
    if score is not None:
        return score
    question = "Is the person in this image riding a bicycle?"
    result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
    confidence = float(result['Yes'])
    logger.info(f"[check_bicycle] Confidence of finding bicycle in {img_path} is {confidence}")
    return confidence
def check_segway(model, tokenizer, processor, img_path, VID_NAME, STATS, score):
    """
    Run VQA on a crop to check for a Segway, unicycle, or balance-car rider.
    Return a confidence exceeding the threshold, or zero if no check passes.
    """
    logger = get_logger(VID_NAME)
    if score is not None:
        return score
    for qs in ['segway', 'unicycle', 'balance car']:
        question = f"Is the person in this image riding a {qs}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
        confidence = float(result['Yes'])
        logger.info(f"[check_{qs}] Confidence of finding segway in {img_path} is {confidence}")
        if confidence > 0.6:
            return confidence
    return 0.0

def check_skateboard(model, tokenizer, processor, img_path, VID_NAME, STATS, prev_evidence, score=None):
    """
    Run VQA on a crop to check for a skateboard rider.
    Return the confidence pair, checking identity and reusing cached scores when available.
    """
    logger = get_logger(VID_NAME)
    qs_list = ['skateboarding']
    if prev_evidence:
        similarity = compare_two_faces(VID_NAME, STATS, model, tokenizer, processor, img_path, prev_evidence)
        if similarity < 0.6:
            logger.info(f"[check_skateboard]Low similarity")
            return 0, 0
    if score is not None:
        return score, score
    else:
        logger.info("No score found in the JSON cache; query the LLM")
        for qs in qs_list:
            question = f'''Is the person in this image {qs}?Check strictly for the physical presence of a skateboard on the ground.
            A skateboard = a separate wooden (or plastic) board with **four wheels**.
            Shoes, feet, shadows, pants, or unusual walking posture are NOT skateboards.
            '''
            result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
            confidence = float(result['Yes'])
            return confidence, confidence


def check_dino_result(model, tokenizer, processor, frame_evidence_dir, img_name, VID_NAME, STATS, check_type="skateboard", prev_evidence = None):
    logger = get_logger(VID_NAME)
    evidence_list = sorted(glob.glob(os.path.join(frame_evidence_dir, f"{img_name}_[0-9]*.jpg")))
    if check_type in ['posture', 'cart']:
        ts = 0.6
    else:
        ts = 0.7
    #     check_type = 'skateboard_yhc' 
    logger.info(f"[check_{check_type}] Find {len(evidence_list)} cropped files for {img_name}")
    scores = {}
    normal_scores = {}
    score_ = 0
    cache_exist = False
    anomaly_cache_path = os.path.join(frame_evidence_dir, 'anomaly_cache.json')   
    anomaly_cache_path =  anomaly_cache_path.replace("cache/", "")

    if os.path.exists(anomaly_cache_path):
        with open(anomaly_cache_path, "r") as f:
            cache = json.load(f)
    else:
        cache = {}
    
    for evidence_path in evidence_list:
        try:
            score = cache[evidence_path][check_type]
            logger.info(f"Read from {anomaly_cache_path}: {evidence_path}, {check_type} anomaly score={score}")
            cache_exist = True
        except:
            score = None
            logger.info(f"No cached score in {anomaly_cache_path} for {evidence_path} ({check_type})")

        if check_type == "skateboard":
            ts = 0.7
            score, org_score = check_skateboard(model, tokenizer, processor, evidence_path, VID_NAME, STATS, prev_evidence, score)
        elif check_type == "segway":
            ts = 0.6
            score = check_segway(model, tokenizer, processor, evidence_path, VID_NAME, STATS, score)

        elif check_type == "bicycle":
            ts = 0.7
            score = check_bicycle(model, tokenizer, processor, evidence_path, VID_NAME, STATS, score)
        elif check_type == "posture":
            ts=0.6
            score, org_score = check_posture(model, tokenizer, processor, evidence_path, VID_NAME, STATS, prev_evidence, score)
        elif check_type == "cart":
            ts=0.6
            score, flag = check_cart(model, tokenizer, processor, evidence_path, VID_NAME, STATS, score)
        else:
            ts=0.7
        cache.setdefault(evidence_path, {})
        if not cache_exist:
            if check_type in ['skateboard',"skateboard_yhc", 'posture']:
                cache[evidence_path][check_type] = org_score
            else:
                cache[evidence_path][check_type] = score
            with open(anomaly_cache_path, "w") as f:
                json.dump(
                    cache,
                    f,
                    indent=2,
                    sort_keys=True  # ✅ Sort dictionary keys
                )
            logger.info(f"For {evidence_path}, save {check_type} anomaly score {score} to {anomaly_cache_path}")

        
        scores[evidence_path] = score
        normal_scores[evidence_path] = score_
        logger.info(f"[check_{check_type}] {evidence_path} → score={score:.4f}")
    valid_scores = {p: s for p, s in scores.items() if s >= ts}

    if not valid_scores:
        logger.info(f"[check_{check_type}] ❌ No valid evidence found for {img_name}")
        # Delete all low-score files
        # for p in evidence_list:
        #     if os.path.exists(p):
        #         os.remove(p)
                # logger.info(f"[check_{check_type}] 🗑️ Deleted low-score evidence: {p}")
        return False, prev_evidence, 0
    # Find the candidate with the highest score
    best_path = max(valid_scores, key=valid_scores.get)
    best_score = valid_scores[best_path]

    logger.info(f"[check_{check_type}] 🏆 Best abnormal evidence: {best_path} (score={best_score:.4f})")
    # score_ = 1 - check_walking(model, processor, best_path)

    # logger.info(f"[check_{check_type}] 🏆 Best normal evidence: {best_path} (score={score_:.4f})")

    # Rename the highest-scoring sample to the standard filename
    # final_dir = frame_evidence_dir.replace("anomaly", "result")
    # os.makedirs(final_dir, exist_ok=True)   # ⭐ Create the directory automatically
    # final_path = os.path.join(final_dir, f"{img_name}.jpg")
    # shutil.copy2(best_path, final_path)
    # logger.info(f"[check_{check_type}] ✅ Found, and saved best evidence as {final_path}")
    # Delete the remaining files, including low-score files and other non-best high-score files
    # for p in evidence_list:
    #     if p != best_path and os.path.exists(p):
    #         os.remove(p)
            # logger.info(f"[check_{check_type}] 🗑️ Deleted non-best evidence: {p}")
    return True, best_path, best_score




def check_speed(vid_name, CROP_DIR, frame_name, label):
    logger = get_logger(vid_name)

    key_name = f"{vid_name}_{frame_name}.jpg"
    # Maximum object speed in the frame
    try:
        speed = SPEED_DICT[key_name]["zscore"]
        bbox = SPEED_DICT[key_name]["bbox"]
    except:
        speed = None
        bbox = None

    if bbox is not None:
        logger.info(f"[check_speed] Speed of {label} in {key_name} is {speed}")
                # Save path
        save_dir = f"{CROP_DIR}/cache"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{frame_name}_optical.jpg")
        real_img_path = f"{DATA_ROOT}/shanghaitech/testing/frames/{vid_name}/{frame_name}.jpg"
        if speed >= 0.8:
            save_bbox_crop(real_img_path, bbox, label=label, save_path=save_path)
            logger.info(f"Abnormal speed detected; optical-flow crop saved to: {save_path}")
            return speed, save_path

        else:
            logger.info(f"No abnormal optical-flow speed detected")
            return speed, None


    else:
        logger.info(f"[check_speed] {label} dosen't exist in {key_name}")
    return None, None


    




def check_obj_confidence_yolo(image_path, obj, VID_NAME, CROP_DIR, 
                              model_path=f"{YOLO_V8_WEIGHTS}",
                              device="cuda"):
    logger = get_logger(VID_NAME)

    # Allowed classes
    if obj in ["car", "cart", "motorcycle"]:
        obj_list = ["car", "truck", "bus", "motorcycle"]
    elif obj == "bicycle":
        obj_list = ["bicycle"]
    elif obj == "skateboard":
        obj_list = ["skateboard", "motorcycle"]
    else:
        raise TypeError("Unsupported class")
    # Load YOLO
    model = YOLO(model_path)
    model.to(device)

    # Inference
    results = model(image_path, verbose=False)
    if len(results) == 0 or len(results[0].boxes) == 0:
        return 0.0, None

    r = results[0]
    boxes = r.boxes
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    names = r.names  # Class-name mapping

    # Check whether YOLO supports the required classes
    for name in obj_list:
        if name not in names.values():
            raise ValueError(f"❌ Target '{name}' is not among the model classes. Supported classes include: {list(names.values())[:20]}")

    # Collect confidences and bounding boxes for all target classes
    candidate_boxes = []
    for name in obj_list:
        obj_id = [k for k, v in names.items() if v == name][0]

        for conf, cid, box in zip(confs, cls_ids, boxes.xyxy):
            if cid == obj_id:
                candidate_boxes.append((float(conf), box.cpu().numpy(), name))

    if candidate_boxes:
        # ================================
        # ⭐ Select the detection with the highest confidence
        # ================================
        best_conf, best_box, best_name = max(candidate_boxes, key=lambda x: x[0])
        best_conf = round(best_conf, 4)

        logger.info(f"[check_obj_confidence_yolo] {image_path} → best {best_name}, conf={best_conf}")

        # ================================
        # ⭐ Crop the highest-confidence detection
        # ================================
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        x1, y1, x2, y2 = map(int, best_box)
        crop = img.crop((x1, y1, x2, y2))
        best_conf_save = round(best_conf, 2)
        # Save path
        if CROP_DIR:
            save_dir = f"{CROP_DIR}/cache"
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, os.path.basename(image_path))
            save_path = save_path.replace(".jpg", f"_{best_name}_{best_conf_save}_yolo.jpg")
            # === Do not overwrite existing files ===
            if os.path.exists(save_path):
                print(f"⚠️ File already exists; skip saving: {save_path}")
            else:
                crop.save(save_path)
                print(f"✅ Saved successfully: {save_path}")

            logger.info(f"[check_obj_confidence_yolo] 🖼️ Saved the cropped image to: {save_path}")

            return best_conf, save_path
        return best_conf, best_name

    # If no target is detected, log the detected classes and their confidences
    logger.info(f"[YOLO]⚠️ No target {obj_list} detected in {image_path}")
    detected = {}
    for cid, conf in zip(cls_ids, confs):
        cname = names.get(cid, f"id_{cid}")
        detected.setdefault(cname, []).append(float(conf))
    msg = "🔍 Detected classes:\n"
    for cname, conf_list in sorted(detected.items(), key=lambda x: -max(x[1])):
        msg += f"   {cname:<15} → max_conf = {max(conf_list):.4f}, count = {len(conf_list)}\n"
    logger.info(msg.strip())
    if CROP_DIR:
        return 0.0, None  
    else:
        return 0.0, None


def check_car_speed(VID_NAME, image_path, action='car'):
    logger = get_logger(VID_NAME)
    if action == 'car':
        ts = 0.15
    elif action == 'bicycle':
        ts = 0.05
    key = f"{image_path[-15:-8]}_{image_path[-7:-4]}.jpg"
    vehicle_types = ['car', 'motorcycle', 'bicycle', 'truck']
    try:
        car_speed = max(SPEED_DICT[key]['zscore'] for v in vehicle_types)
    except:
        car_speed = 0.0  # Default speed when no cached measurement is available
    if car_speed < ts:
        logger.info(f"[checking_speed] The {action} speed is {car_speed}, below {ts}; classify the vehicle as stationary")
        return True
    else:
        logger.info(f"[checking_speed] The {action} speed is {car_speed}, above {ts}; classify the vehicle as moving")
        return False

