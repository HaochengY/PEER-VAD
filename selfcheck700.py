from groundingdino_api import invoke_grounding
from paths import DATA_ROOT, DINO_PYTHON, DINO_ROOT, QWEN_MODEL, WORK_ROOT, YOLO_V8_WEIGHTS, YOLO_WEIGHTS
import json
import math
import torch
from PIL import Image
from transformers import Qwen2VLProcessor, Qwen2VLForConditionalGeneration,AutoTokenizer
import os
import shutil
import time
import traceback
import logging
from datetime import datetime
import glob
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
def simple_vqa_single_image(
    model,
    processor,
    image_path: str,
    question: str,
    lang: str = "en",
    device: str = "cuda",
    max_new_tokens: int = 500,
):
    """
    Run visual question answering on one image (return the model answer without probabilities).
    Args:
        model: Loaded Qwen2-VL model
        processor: Corresponding Qwen2VLProcessor
        image_path: Image path
        question: Question text
        lang: 'en' or 'zh'
        device: Execution device
        max_new_tokens: Maximum number of generated tokens
    Returns:
        str: Model answer text
    """
    image = Image.open(image_path).convert("RGB")

    prompt = f"{question}"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], return_tensors="pt")
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    with torch.no_grad():
        generated_ids = model.generate(**batch, max_new_tokens=max_new_tokens)
        answer = processor.tokenizer.decode(
            generated_ids[0][batch["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

    return answer



def build_messages(image, question, lang="en", prob=True):
    """Build the model input messages."""
    if lang == "zh":
        instr = "You must answer only Yes or No. Do not output anything else."
    else:
        if prob:
            instr = "You must answer with 'Yes' or 'No' only."
        else:
            instr = ""
    q = f"{question}\n\n{instr}"
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": q}]}]


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def forward_last_logits(model, inputs):
    """Return only the logits for the last token."""
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.logits[:, -1, :]


def append_token(inputs, token_id):
    """Append one token to the input sequence."""
    device = inputs["input_ids"].device
    new_id = torch.tensor([[token_id]], device=device, dtype=inputs["input_ids"].dtype)
    new_mask = torch.ones((1, 1), device=device, dtype=inputs["attention_mask"].dtype)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], new_id], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], new_mask], dim=1)
    return inputs


def seq_logprob(model, tokenizer, base_inputs, text):
    """Compute the log probability of a sequence."""
    token_ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(token_ids) == 0:
        return float("-inf")

    inputs = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in base_inputs.items()}

    total = 0.0
    for tid in token_ids:
        logits = forward_last_logits(model, inputs)
        logprobs = torch.log_softmax(logits, dim=-1)
        total += float(logprobs[0, tid].item())
        inputs = append_token(inputs, tid)
    return total


def yes_no_probability_and_answer(model, tokenizer, processor, image_path, question, lang="en", device="cuda"):
    """Return Yes/No probabilities and the answer for a single image."""
    STATS["INVOKE_LLM"] += 1
    llm_start_time = time.time()
    image = Image.open(image_path).convert("RGB")
    messages = build_messages(image, question, lang=lang)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[text], images=[image], return_tensors="pt")
    batch = to_device(batch, device)

    lp_yes = seq_logprob(model, tokenizer, batch, "Yes")
    lp_no = seq_logprob(model, tokenizer, batch, "No")

    m = max(lp_yes, lp_no)
    p_yes = math.exp(lp_yes - m)
    p_no = math.exp(lp_no - m)
    z = p_yes + p_no

    with torch.no_grad():
        gen_ids = model.generate(**batch, max_new_tokens=50)
        real_answer = tokenizer.decode(gen_ids[0][batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        full_output = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
    STATS["LLM_TIME"] += (time.time() - llm_start_time)
    return {
        "Yes": round(p_yes / z, 4),
        "No": round(p_no / z, 4),
        "Answer": real_answer,
        "FullOutput": full_output
    }


import torch
from PIL import Image

def compare_two_faces(model, tokenizer, processor, img1_path, img2_path,
                      lang="en", resize_to=(512, 512)):
    """
    Resize both images to a fixed size, concatenate them, and ask the model whether they show the same person.

    Args:
        resize_to (tuple[int,int]): Shared image size, such as (512,512)
    """
    # --- Read the images and resize them to the same dimensions ---
    if not os.path.exists(img1_path):
        print(f"❌ File not found: {img1_path}")
        return 0
    if not os.path.exists(img2_path):
        print(f"❌ File not found: {img2_path}")
        return 0
    base_dir = os.path.dirname(os.path.dirname(img1_path))  # Up to crop/01_0055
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

    # ✅ Ensure that the directory exists (not the file)
    # os.makedirs(os.path.dirname(save_json_path), exist_ok=True)

    # ✅ Initialize an empty dictionary if the file does not exist
    if os.path.exists(save_json_path):
        with open(save_json_path, "r") as f:
            cache = json.load(f)
    else:
        cache = {}

    if save_name in cache:
        similarity = cache[save_name]['similarity']
        logger.info(f"[compare faces] Read directly from {save_json_path}: similarity {similarity}")
        logger.debug(f"[compare faces]{os.path.basename(img1_path)} vs {os.path.basename(img2_path)} → confidence={similarity:.3f}")
        
        return similarity

    else:
        # New values or other logic can be added here
        # --- Concatenate ---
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
            lang=lang
        )

        confidence = float(result.get("Yes", 0))
        logger.debug(f"[compare faces]{os.path.basename(img1_path)} vs {os.path.basename(img2_path)} → confidence={confidence:.3f}")
        logger.info(f"concat img at {save_path} with similarity {confidence}")
        cache[save_name] = {"path":save_path,
                            "similarity": confidence}
        with open(save_json_path, "w") as f:
            json.dump(
                cache,
                f,
                indent=2
            )
    return confidence

def run_grounding(img_path, frame_name, qs="Person", appearance="anomaly"):
    # clear_crop_dir()
    frame_evidence_dir = os.path.join(CROP_DIR, appearance)
    os.makedirs(frame_evidence_dir, exist_ok=True)
    
    logger.debug(f"Trying to find cache from track folder: {frame_evidence_dir}")
    # for file in os.listdir(frame_evidence_dir):
        # if file == f"{frame_name}.jpg":
        #     logger.info(f"Found existing crop: {os.path.join(frame_evidence_dir, file)}, skipping grounding.")
        #     return file
    logger.debug(f"No cache from track folder: {frame_evidence_dir}")
    tmp_name = qs.lower()
    tmp_frame_evidence_dir = os.path.join(CROP_DIR, 'cache', tmp_name)
    os.makedirs(tmp_frame_evidence_dir, exist_ok=True)
    logger.debug(f"Trying to find all cache from track folder: {tmp_frame_evidence_dir}")
    cached_img = []
    for file in os.listdir(tmp_frame_evidence_dir):
        if file.startswith(frame_name):
            cached_img.append(file)
    if len(cached_img) > 0:
        logger.debug(f"Found {len(cached_img)} cached crop: {os.path.join(tmp_frame_evidence_dir, file)}.")
        for img_name in cached_img:
            src = os.path.join(tmp_frame_evidence_dir, img_name)
            dst = os.path.join(frame_evidence_dir, img_name)  # Can be replaced with a different destination path
            try:
                shutil.copy(src, dst)
                logger.debug(f"Copied cached image: {src} → {dst}")
            except Exception as e:
                logger.error(f"❌ Failed to copy {img_name}: {e}")
        return
    logger.info(f"No cached crop from {tmp_frame_evidence_dir}.")
    
    logger.info(f"Running with question:{qs}")
    dino_start_time = time.time()
    STATS["INVOKE_DINO"] += 1
    try:
        invoke_grounding(
            img_path, qs, os.path.join(tmp_frame_evidence_dir, str(frame_name)),
            f"{WORK_ROOT}/GroundingDINOresult",
        )
    finally:
        STATS["DINO_TIME"] += time.time() - dino_start_time

    for file in os.listdir(tmp_frame_evidence_dir):
        if file.startswith(frame_name):
            cached_img.append(file)
    if len(cached_img) > 0:
        logger.info(f"Generate {len(cached_img)} crop: {tmp_frame_evidence_dir}.")
        for img_name in cached_img:
            src = os.path.join(tmp_frame_evidence_dir, img_name)
            dst = os.path.join(frame_evidence_dir, img_name)  # Can be replaced with a different destination path
            try:
                shutil.copy(src, dst)
                logger.info(f"Copied cached image: {src} → {dst}")
            except Exception as e:
                logger.error(f"❌ Failed to copy {img_name}: {e}")
        return

def find_last_frame(img_path):
    """Find the path to the previous frame."""
    folder, name = os.path.split(img_path)
    stem, ext = os.path.splitext(name)
    prev = int(stem) - 1
    prev_path = os.path.join(folder, f"{prev:03d}{ext}")
    return prev_path if os.path.exists(prev_path) else None

def find_next_frame(img_path):
    """Find the path to the next frame."""
    folder, name = os.path.split(img_path)
    stem, ext = os.path.splitext(name)
    prev = int(stem) + 1
    prev_path = os.path.join(folder, f"{prev:03d}{ext}")
    return prev_path if os.path.exists(prev_path) else None

def check_skateboard(model, processor, img_path, prev_evidence):
    """
    Run VQA on a crop to score skateboard presence.
    Return the accepted score (or zero) and the raw confidence.
    """
    qs_list = ['skateboarding', 'riding a motorcycle']
    qs_list = ['skateboarding']

    for qs in qs_list:
        question = f"Is the person in this image {qs}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
        confidence = float(result['Yes'])
        similarity = -1
        if prev_evidence:
            similarity = compare_two_faces(model, tokenizer, processor, img_path, prev_evidence)
            if similarity < 0.6:
                logger.info(f"[check_skateboard]Score before considering similarity: {confidence}")
        # cache_path = img_path.replace("anomaly", "cache/person")
        logger.info(f"[check_skateboard] Confidence of finding {qs} is {confidence}(with similarity {similarity})")
        if confidence > 0.7:
            return confidence, confidence
    return 0, confidence

def check_yhc_skateboard(model, processor, img_path, prev_evidence):
    """
    Run VQA on a crop with a strict physical-skateboard prompt.
    Return the accepted score (or zero) and the raw confidence.
    """
    qs_list = ['skateboarding', 'riding a motorcycle']
    qs_list = ['skateboarding']

    for qs in qs_list:
        question = f'''Is the person in this image {qs}?Check strictly for the physical presence of a skateboard on the ground.
        A skateboard = a separate wooden (or plastic) board with **four wheels**.
        Shoes, feet, shadows, pants, or unusual walking posture are NOT skateboards.
        '''
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
        confidence = float(result['Yes'])
        similarity = -1
        if prev_evidence:
            similarity = compare_two_faces(model, tokenizer, processor, img_path, prev_evidence)
            if similarity < 0.6:
                logger.info(f"[check_skateboard]Score before considering similarity: {confidence}")
        # cache_path = img_path.replace("anomaly", "cache/person")
        logger.info(f"[check_skateboard] Confidence of finding {qs} is {confidence}(with similarity {similarity})")
        if confidence > 0.7:
            return confidence, confidence
    return 0, confidence
def check_posture(model, processor, img_path, prev_evidence):
    """
    Run VQA on a crop to score fighting, jumping, and kicking.
    Return the accepted score, raw confidence, and matched posture (or None).
    """

    for post in ['fighting', 'jumping', 'kicking']:
        question = f"Is the person in this image {post}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
        confidence = float(result['Yes'])
        similarity = -1
        if prev_evidence:
            similarity = compare_two_faces(model, tokenizer, processor, img_path, prev_evidence)
            if similarity < 0.6:
                logger.info(f"[check_{post}]Score before considering similarity: {confidence}")
        logger.info(f"[check_{post}] Confidence of abnormal is {confidence}(with similarity {similarity})")

        # logger.info(f"[check_{post}] Confidence of finding runner in {img_path} is {confidence}")
        if confidence > 0.6:
            return confidence, confidence, post
    return 0, confidence, None

def check_yhc(model, processor, img_path, question):
    """
    Run VQA on the crop using the supplied question.
    Return the model Yes confidence.
    """
    result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
    confidence = float(result['Yes'])
    return confidence
def check_bicycle(model, processor, img_path):
    """
    Run VQA on a crop to score whether the person is riding a bicycle.
    Return the model Yes confidence.
    """
    question = "Is the person in this image riding a bicycle?"
    result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
    confidence = float(result['Yes'])
    logger.info(f"[check_bicycle] Confidence of finding bicycle in {img_path} is {confidence}")
    return confidence


def check_cart(model, processor, img_path, prev_evidence):
    """
    Run VQA on a crop to score walking with a trolley or cart.
    Return the confidence and the matched posture label (or None).
    """
    confidence = 0.0
    similarity = 1
    # if prev_evidence:
    #     similarity = compare_two_faces(model, tokenizer, processor, img_path, prev_evidence)
    #     if similarity < 0.6:
    #         logger.info(f"[check_cart]Score before considering similarity: {confidence}")
    #         return 0.0, None
    for post in ['walking with a trolley or cart']:
        question = f"Is the person in this image {post}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
        confidence = float(result['Yes'])

        logger.info(f"[check_cart] Confidence of abnormalin {img_path} is {confidence}(with similarity {similarity})")

        # logger.info(f"[check_{post}] Confidence of finding runner in {img_path} is {confidence}")
        if confidence > 0.6:
            return confidence, post
    return confidence, None


# ==================== Utility functions ==================== #

def check_dino_result(frame_evidence_dir, img_name, check_type="skateboard", prev_evidence = None):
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
    anomaly_cache_path = os.path.join(frame_evidence_dir, 'anomaly_cache.json')    
    if os.path.exists(anomaly_cache_path):
        with open(anomaly_cache_path, "r") as f:
            cache = json.load(f)
    else:
        cache = {}
    
    for evidence_path in evidence_list:
        try:
            score = cache[evidence_path][check_type]
            logger.info(f"Read directly from {anomaly_cache_path}: {evidence_path}, {check_type} anomaly score {score}")
        except:
            logger.info(f"{anomaly_cache_path} has no cached score for {evidence_path}, anomaly type {check_type}")

            # if check_type == "skateboard":
            #     ts = 0.7
            #     score, org_score = check_skateboard(model, processor, evidence_path, prev_evidence)
            if check_type == "skateboard":
                ts = 0.7
                score, org_score = check_yhc_skateboard(model, processor, evidence_path, prev_evidence)
                
            elif check_type == "bicycle":
                ts = 0.7
                score = check_bicycle(model, processor, evidence_path)
            elif check_type == "posture":
                ts=0.6
                score, org_score, flag = check_posture(model, processor, evidence_path, prev_evidence)
            elif check_type == "cart":
                ts=0.6
                score, flag = check_cart(model, processor, evidence_path, prev_evidence)
            else:
                ts=0.7
            cache.setdefault(evidence_path, {})

            if check_type in ['skateboard',"skateboard_yhc", 'posture']:
                cache[evidence_path][check_type] = org_score
            else:
                cache[evidence_path][check_type] = score
            with open(anomaly_cache_path, "w") as f:
                json.dump(
                    cache,
                    f,
                    indent=2,
                    sort_keys=True  # ✅ Sort by key
                )
            logger.info(f"Saved the score for {evidence_path}, {check_type} anomaly score {score}, to {anomaly_cache_path}")

            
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
    # Find the highest-scoring candidate
    best_path = max(valid_scores, key=valid_scores.get)
    best_score = valid_scores[best_path]

    logger.info(f"[check_{check_type}] 🏆 Best abnormal evidence: {best_path} (score={best_score:.4f})")
    # score_ = 1 - check_walking(model, processor, best_path)

    # logger.info(f"[check_{check_type}] 🏆 Best normal evidence: {best_path} (score={score_:.4f})")

    # Rename the highest-scoring sample to the standard name
    final_path = os.path.join(frame_evidence_dir, f"{img_name}.jpg")
    # shutil.move(best_path, final_path)
    logger.info(f"[check_{check_type}] ✅ Found, and saved best evidence as {best_path}")
    # Delete the remaining samples (including low-score samples and other high-scoring samples that are not the best)
    # for p in evidence_list:
    #     if p != best_path and os.path.exists(p):
    #         os.remove(p)
            # logger.info(f"[check_{check_type}] 🗑️ Deleted non-best evidence: {p}")
    return True, best_path, best_score

from ultralytics import YOLO
import torch
def check_car_speed(image_path):
    speed_dict_org = json.load(open(f"{WORK_ROOT}/all_z_speed_2.json"))
    key = f"{image_path[-15:-8]}_{image_path[-7:-4]}.jpg"
    car_speed = max(speed_dict_org[key]['car'], speed_dict_org[key]['motorcycle'], speed_dict_org[key]['bicycle'], speed_dict_org[key]['truck'])
    if car_speed < 0.15:
        logger.info(f"[checking_car_speed] Vehicle speed in the image is {car_speed}, below 0.5; the vehicle is stationary")
        return True
    else:
        logger.info(f"[checking_car_speed] Vehicle speed in the image is {car_speed}, above 0.5; the vehicle is moving")
        return False


def check_obj_confidence_yolo(image_path, obj, model_path=f"{YOLO_V8_WEIGHTS}", device="cuda"):
    if obj == "car":
        obj_list = ["car", "truck", "bus"]
    elif obj == "bicycle":
        obj_list = ["bicycle", "motorcycle"]
    model = YOLO(model_path)
    model.to(device)

    # Run inference
    results = model(image_path, verbose=False)
    if len(results) == 0 or len(results[0].boxes) == 0:
        return 0.0

    r = results[0]
    boxes = r.boxes
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    names = r.names
    # YOLO model class mapping
    # Validate the class names
    for obj in obj_list:
        if obj not in names.values():
            raise ValueError(f"❌ Target '{obj}' is not among the model classes. Available classes include: {list(names.values())[:10]} ...")

    # Collect confidence scores for all target classes
    all_obj_confs = []
    for obj in obj_list:
        obj_id = [k for k, v in names.items() if v == obj][0]
        obj_confs = [float(conf) for conf, cid in zip(confs, cls_ids) if cid == obj_id]
        all_obj_confs.extend(obj_confs)

    # If any target was detected
    if all_obj_confs:
        max_conf = round(max(all_obj_confs), 4)
        logger.info(f"[check_obj_confidence_yolo] ✅ {image_path} detected one of {obj_list} with max_conf = {max_conf:.4f}")
        save_dir = f"{CROP_DIR}/anomaly"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, os.path.basename(image_path))
        r.save(save_path)
        if logger:
            logger.info(f"[check_obj_confidence_yolo] 🖼️ Saved the detection image to: {save_path}")

        return max_conf

    # If no target was detected, print the detected classes and their confidence scores
    logger.debug(f"⚠️ No target detected: {obj_list} in {image_path}")
    detected = {}
    for cid, conf in zip(cls_ids, confs):
        cname = names.get(cid, f"id_{cid}")
        detected.setdefault(cname, []).append(float(conf))
    msg = "🔍 Detected classes:\n"
    for cname, conf_list in sorted(detected.items(), key=lambda x: -max(x[1])):
        msg += f"   {cname:<15} → max_conf = {max(conf_list):.4f}, count = {len(conf_list)}\n"
    logger.debug(msg.strip())

    return 0.0


import os
import json
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
import re
import itertools


def clean_memory(memory_path, mode='max'):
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


def evaluate_video(vid_name, duration, mode=None):
    try:
        # Path definitions
        df_path = f"{WORK_ROOT}/df_dict/{vid_name}.csv"
        if not mode:
            json_path = f"{WORK_ROOT}/result/{vid_name}/original_memory_{vid_name}_{VERSION}.json"
        else:
            json_path = f"{WORK_ROOT}/result/{vid_name}/{mode}_memory_{vid_name}_{VERSION}.json"

        out_dir = f"{WORK_ROOT}/result/{vid_name}"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"metrics_{VERSION}.txt")

        # 1️⃣ Read the data
        df = pd.read_csv(df_path)
        res = json.load(open(json_path))
        # anomaly = list(res.keys())[0]
        pred = []
        for k,v in res.items():
            pred.extend(v['period'])
        pred = sorted(list(set(pred)))

        # 2️⃣ Extract the frames corresponding to pred2
        pred_files = []
        for p in pred:
            parts = p.split("/")
            vid = parts[-2]      
            frame = parts[-1]   
            formatted = f"{vid}_{frame}"  
            pred_files.append(formatted)

        df["pred2"] = df["frame"].apply(lambda x: 1 if x in pred_files else 0)

        # 3️⃣ Convert the types
        for col in ["label", "pred", "pred2"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # === 4️⃣ Compute AUC ===
        try:
            auc_pred = roc_auc_score(df["label"], df["pred"])
        except Exception as e:
            print(f"⚠️ Failed to compute AUC_pred: {e}")
            auc_pred = 0

        try:
            auc_pred2 = roc_auc_score(df["label"], df["pred2"])
        except Exception as e:
            print(f"⚠️ Failed to compute AUC_pred2: {e}")
            auc_pred2 = 0

        # === 5️⃣ Compute confusion matrices ===
        try:
            cm_pred = confusion_matrix(df["label"], (df["pred"] >= 0.5).astype(int))
        except Exception as e:
            print(f"⚠️ Failed to compute cm_pred: {e}")
            cm_pred = None

        try:
            cm_pred2 = confusion_matrix(df["label"], df["pred2"])
        except Exception as e:
            print(f"⚠️ Failed to compute cm_pred2: {e}")
            cm_pred2 = None

        # === 6️⃣ Classification reports ===
        try:
            report_pred = classification_report(
                df["label"],
                (df["pred"] >= 0.5).astype(int),
                digits=4,
                zero_division=0
            )
        except Exception as e:
            print(f"⚠️ Failed to compute report_pred: {e}")
            report_pred = None

        try:
            report_pred2 = classification_report(
                df["label"],
                df["pred2"],
                digits=4,
                zero_division=0
            )
        except Exception as e:
            print(f"⚠️ Failed to compute report_pred2: {e}")
            report_pred2 = None
        try:
            # --- Original scores ---
            raw_pred = df["pred"].astype(float)
            raw_pred2 = df["pred2"].astype(float)
            # --- Exponentially weighted smoothing (EWMA) ---
            smooth_pred = raw_pred.ewm(span=10, adjust=True).mean()
            smooth_pred2 = raw_pred2.ewm(span=10, adjust=True).mean()
        # --- Compute AUC ---
            auc_smooth_pred = roc_auc_score(df["label"], smooth_pred)
            auc_smooth_pred2 = roc_auc_score(df["label"], smooth_pred2)
        except Exception as e:
            print(f"⚠️ Failed to compute smoothed AUC: {e}")
        # 6️⃣ Write the results
        with open(out_path, "w") as f:
            f.write(f"📊 Evaluation for {vid_name}\n")
            f.write(f"🕒 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f'LLM calls: {STATS["INVOKE_LLM"]}, total time {STATS["LLM_TIME"]:.2f}s, average time {STATS["LLM_TIME"]/STATS["INVOKE_LLM"] if STATS["INVOKE_LLM"] else 0:.2f}s\n')
            f.write(f'GroundingDINO calls: {STATS["INVOKE_DINO"]}, total time {STATS["DINO_TIME"]:.2f}s, average time {STATS["DINO_TIME"]/STATS["INVOKE_DINO"] if STATS["INVOKE_DINO"] else 0:.2f}s\n')
            f.write(f"🕒 Cost Time: {duration}\n")
            f.write("="*50 + "\n\n")
            f.write(f"AUC (label vs pred):  {auc_pred:.4f}\n")
            f.write(f"AUC (label vs smoothed pred):  {auc_smooth_pred:.4f}\n")
            f.write(f"AUC (label vs pred2): {auc_pred2:.4f}\n\n")
            f.write(f"AUC (label vs smoothed pred2):  {auc_smooth_pred2:.4f}\n")

            f.write("="*50 + "\n")
            f.write("Confusion Matrix (pred):\n")
            f.write(f"{cm_pred}\n\n")
            f.write("Confusion Matrix (pred2):\n")
            f.write(f"{cm_pred2}\n\n")
            f.write("="*50 + "\n")
            f.write("Classification Report (pred):\n")
            f.write(report_pred + "\n")
            f.write("Classification Report (pred2):\n")
            f.write(report_pred2 + "\n")

        logger.info(f"✅ Done! Results saved to {out_path}")
        if not mode:
            df.to_csv(os.path.join(out_dir, f"detailed_results_{VERSION}.csv"), index=False)
            logger.info(f"AUC: pred={auc_pred:.4f}, pred2={auc_pred2:.4f}")
        else:
            df.to_csv(os.path.join(out_dir, f"detailed_{mode}_results_{VERSION}.csv"), index=False)
            logger.info(f"AUC ({mode}): pred={auc_pred:.4f}, pred2={auc_pred2:.4f}")          
        return auc_pred, auc_smooth_pred, auc_pred2, auc_smooth_pred2

    except Exception as e:
        logger.info(f"❌ Error in evaluating {vid_name}: {e}")
        return -1, -1
    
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
def get_tol(length, l_bar=175):
    e_min = 1
    alpha = 42
    e_max = 10
    e = e_min + alpha * np.log(1 + length/l_bar)
    return min(int(round(e)), e_max)
def upload_memory(new_memory, img_name, appearance, action, save_p=None):
    """
    Update memory:
    - If contiguous with the preceding segment, merge them and remove the later segment;
    - Otherwise, start a new action_n segment.
    """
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
                last_frame_prev = float(find_last_frame(new_memory[prev_key]["period"][-1])[-7:-4])
                first_frame_curr = float(find_last_frame(new_memory[action]["period"][0])[-7:-4])

                
                if last_frame_prev is not None and first_frame_curr <= last_frame_prev + 1:
                    logger.info(f"🔗 Contiguous segments detected: merging {prev_key} + {action}")
                    new_memory[prev_key]["period"].extend(new_memory[action]["period"])
                    new_memory[prev_key]["period"] = list(dict.fromkeys(new_memory[prev_key]["period"]))
                    new_memory[prev_key]["period"].sort(
                        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
                    )
                    del new_memory[action] 
                    key = prev_key
                    stop = True

    # Save
    save_dir = f"{WORK_ROOT}/result/{VID_NAME}"
    os.makedirs(save_dir, exist_ok=True)
    if not save_p:
        save_path = os.path.join(save_dir, f"original_memory_{VID_NAME}_{VERSION}.json")
    else:
        save_path = os.path.join(save_dir, save_p)

    with open(save_path, "w") as f:
        json.dump(
            dict(sorted(new_memory.items(), key=lambda x: x[0])),
            f,
            indent=2
        )
    logger.info(f"Memory saved successfully: {os.path.basename(img_name)} to {save_path}")
    length = len(new_memory[key]["period"])
    tol = get_tol(length)
    return key, new_memory, stop, tol

def setup_logger(vid_name):
    log_dir = f"{WORK_ROOT}/result/{vid_name}/logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{vid_name}_{VERSION}.log")
    # Delete the old log if the file already exists
    if os.path.exists(log_file):
        os.remove(log_file)
    # Create a dedicated logger
    logger = logging.getLogger(vid_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # Avoid duplicate output

    # Clear old handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # File logging
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    # Console logging
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(sh)

    return logger, log_file

def check_speed(vid_name, frame_name, action):
    key_name = f"{vid_name}_{frame_name}.jpg"
    if action in ["running", "jumping", "fighting"]:
        speed_dict = json.load(open(f"{WORK_ROOT}/raft_zscore_speed_smoothed.json"))
        speed = speed_dict.get(key_name, 0.0)
        logger.info(f"[check_speed] Speed for {key_name} is {speed}")
        return speed 

    elif action in ['skateboard']:
        speed_dict = json.load(open(f"{WORK_ROOT}/all_z_speed_2.json"))
        return max(speed_dict[key_name]['motorcycle'], 0)




def usr(memory_path):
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


import smtplib
from email.mime.text import MIMEText
import traceback  # Used to obtain the error traceback

def send_email(content="Hello, this is a test email from Python."):
    # Supply SMTP credentials through environment variables.
    sender = os.environ.get("PEER_VAD_SMTP_USERNAME", "")
    password = os.environ.get("PEER_VAD_SMTP_PASSWORD", "")
    if not sender or not password:
        raise RuntimeError(
            "Set PEER_VAD_SMTP_USERNAME and PEER_VAD_SMTP_PASSWORD before sending email."
        )
    receiver = os.environ.get("PEER_VAD_SMTP_RECIPIENT") or sender

    msg = MIMEText(content, "plain", "utf-8")
    msg["Subject"] = "Script execution error notification"
    msg["From"] = sender
    msg["To"] = receiver

    try:
        server = smtplib.SMTP_SSL(
            os.environ.get("PEER_VAD_SMTP_HOST", "smtp.qq.com"),
            int(os.environ.get("PEER_VAD_SMTP_PORT", "465")),
            timeout=30,
        )
        server.login(sender, password)
        server.sendmail(sender, [receiver], msg.as_string())
        server.quit()
        print("✅ Email sent successfully!")
    except Exception as e:
        print(f"❌ Failed to send email: {e}")


if __name__ == "__main__":
    VERSION = 'v9'
    mode = 'max'
    # model_name = "Qwen/Qwen2-VL-7B-Instruct"
    model_name = f"{QWEN_MODEL}"
    processor = Qwen2VLProcessor.from_pretrained(model_name, trust_remote_code=True,use_fast=False)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    mmg = True
    usr_ = True
    tokenizer = getattr(processor, "tokenizer", None) or AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    # ans = check_yhc(model, processor, "/path/to/your/peer_vad_workspace/debug_exp/example_pair.jpg","Please carefully compare whether these two people depict the **same person**.")
    # print(ans)
    # ==== Global path configuration ====
    # Grounding paths and arguments are handled by invoke_grounding.
    metrics_path = f"{WORK_ROOT}/result/overall_metrics_{VERSION}.csv"

    # Read the file if it exists; otherwise, create it
    if os.path.exists(metrics_path):
        vid_df = pd.read_csv(metrics_path)
    else:
        vid_df = pd.DataFrame(columns=["vid_name", "auc_pred", "auc_pred2"])

    import numpy as np
    vid_list = np.load("file_list.npy", allow_pickle=True).tolist()
    flagg = True
    debug_dict = {}
    for VID_NAME in vid_list:
        try:
            # if VID_NAME not in ["01_0133"]:
            #     continue
            STATS = {
            "INVOKE_DINO": 0,
            "DINO_TIME": 0.0,
            "INVOKE_LLM": 0,
            "LLM_TIME": 0.0
            }
            existed_vid = vid_df['vid_name'].tolist()
            # if VID_NAME in existed_vid:
            #     continue
            CROP_DIR = f"{WORK_ROOT}/GroundingDINOresult/crop/{VID_NAME}"
            INPUT_FOLDER = f"{DATA_ROOT}/shanghaitech/testing/frames/{VID_NAME}"

            # ==== Initialize logging ====
            # Dedicated logger
            logger,log_file = setup_logger(VID_NAME)

            logger.info(f"🚀 Start processing video {VID_NAME} at {log_file}")
            start_time = time.time()
            logger.info(f"Start Time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            logger.info(f"Input folder: {INPUT_FOLDER}")
            logger.info(f"Crop dir: {CROP_DIR}")

            new_memory = {}

            max_fail_streak = 3  # Allow three consecutive failures
            missed_frames = []  # Temporarily record these frame paths and recover them if the action is detected again later
            memory = json.load(open(f"{WORK_ROOT}/ar_mem_3/ar_res_{VID_NAME}.json"))

            unknown_list = []
            retrived = set()
            if os.path.exists(f"{WORK_ROOT}/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"):
                mmg_finished = True
                logger.info("mmg is complete; proceed directly to usr")
            else:
                mmg_finished = False

            if mmg and not mmg_finished:
                for img_name in memory.keys():
                    prev_evidence = None
                    img_path = os.path.join(INPUT_FOLDER, img_name)
                    logger.info(f"Processing: {img_path}")
                    frame_name = img_path.split(".")[0][-3:]
                    behaviour = memory[img_name]
                    # 1️⃣ Check the accuracy of the current frame memory
                    fail_count = 0
                    actions = behaviour['action']
                    detect_flag = False
                    for action in actions:
                        action_key = get_key(new_memory, action)
                        missed_frames.clear()
                        if detect_flag:
                            logger.info(f"Anomaly already detected in this frame, skipping further checks.")
                            continue
                        if action in ("skateboarding", "skating"):
                            action = "skateboard"
                        elif action in ("riding", "riding_bicycle", "cycling", 'motorcycle'):
                            action = "bicycle"
                        elif action in ("car"):
                            action = "car"
                        elif action in ("cart"):
                            action = "cart"
                        elif action in ("running", "jogging", "run", "lying", "jumping"):
                            action = "running"
                        elif action == 'unknown':
                            unknown_list.append(img_name)
                            logger.info(f"Unknown action found in {img_name}, skipping.")
                            continue

                            
                        appearance = 'anomaly'
                        logger.info(f"Processing frame {frame_name} with action :{action}")
                        cur_action, new_memory,_,max_fail_streak = upload_memory(new_memory,img_name,appearance, action_key)
                        # 2️⃣ Backtrack to earlier frames
                        rollback_frames = 200
                        current_path = img_path
                        for step in range(rollback_frames):
                            prev_path = find_last_frame(current_path)
                            if not prev_path:
                                logger.warning("No previous frame found, stopping rollback.")
                                break
                            if prev_path in unknown_list:
                                logger.info(f"⚠️ Frame {prev_path} is marked as unknown, cannot skip it.")
                            else:
                                if prev_path in memory:
                                    prev_action_list = memory[prev_path]['action']
                                    if action in prev_action_list:
                                        logger.info(f"🛑 Frame {prev_path} already in memory, continue rollback.")
                                        current_path = prev_path 
                                        if missed_frames:
                                            logger.info(f"🔄 Found skateboarder again — recovering {len(missed_frames)} missed frames.")
                                            for missed_path in missed_frames:
                                                upload_memory(new_memory,missed_path,appearance,cur_action)
                                            missed_frames.clear()
                                        break
                                    else:
                                        prev_action_list.append(action)
                                        logger.info(f"Update the action for {prev_path}")


                            logger.info(f"↩️  Rollback step {step+1}: {prev_path}")
                            frame_name = prev_path.split(".")[0][-3:]
                            # logger.info(f"[DEBUG] frame_name {frame_name}")
                            frame_evidence_dir = os.path.join(CROP_DIR, appearance)
                            
                            # scorer
                            s_opt = False 
                            s_action = False
                            s_obj = False
                            action_result = -1
                            yolo_result = -1
                            # optical

                            if action in ["skateboard"]:
                                run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                optical_result = check_speed(VID_NAME, frame_name, action)
                                s_opt = optical_result >= 1.0 # Constant
                            elif action in ["cart"]:
                                s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                if not action_result:
                                    run_grounding(prev_path, frame_name=frame_name, qs=f'Cart', appearance=appearance)
                                    s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                optical_result = -999
                                
                            elif action in ["bicycle", "car"]:
        
                                yolo_result = check_obj_confidence_yolo(image_path=prev_path,
                                            obj=action,
                                            model_path=f"{YOLO_WEIGHTS}",
                                            device="cuda")
                                s_obj = yolo_result >= 0.3
                                optical_result = -999
                                if action in ['bicycle'] and not s_obj:
                                    run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                    s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                    

                                if action == 'car':
                                    is_stable = check_car_speed(prev_path)
                                    if is_stable:
                                        # detect_flag = False
                                        s_obj = False
                                        s_opt = False
                                
                            elif action in ["running", "jumping", "fighting"]:
                                # if not detect_flag:
                                # logger.info("Other postures")
                                run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                s_action,prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type='posture',prev_evidence=prev_evidence)
                            
                                optical_result = check_speed(VID_NAME, frame_name, action)
                                s_opt = optical_result >= 1.0 # Always present
                            detect_flag = s_obj or s_action
                            if not detect_flag:
                                if action in ['skateboard']:
                                    optical_result = -999
                                    s_opt = "-"
                                else:
                                    detect_flag = s_opt

                            logger.info(f"=======frame {frame_name}========")
                            logger.info(f" Small-object score: {action_result}, anomalous: {s_action}")
                            logger.info(f"YOLO score: {yolo_result}, anomalous: {s_obj}")
                            logger.info(f"Optical-flow score: {optical_result:.3f}, anomalous: {s_opt}")
                            logger.info(f"Anomalous: {detect_flag}")
                            logger.info("=================================")

                            if detect_flag:
                                # === Save the backtracked frame information ===
                                if missed_frames:
                                    logger.info(f"🔄 Found {action} again — recovering {len(missed_frames)} missed frames.")
                                    for missed_path in missed_frames:
                                        upload_memory(new_memory,missed_path,appearance,cur_action)
                                    missed_frames.clear()
                                _, _, stop,max_fail_streak = upload_memory(new_memory,prev_path,appearance,cur_action)
                                if stop:
                                    break
                                current_path = prev_path
                                fail_count = 0  

                            if not detect_flag:
                                fail_count += 1
                                missed_frames.append(prev_path)
                                logger.info(f"⚠️ No {action} in {prev_path} (fail streak {fail_count}/{max_fail_streak})")
                                current_path = prev_path

                                if fail_count >= max_fail_streak:
                                    logger.info(f"🛑 Consecutively failed {max_fail_streak} times. Stopping rollback.")
                                    break

                        # Roll forward
                        missed_frames.clear()
                        current_path = img_path
                        fail_count = 0
                        for step in range(rollback_frames):
                            prev_path = find_next_frame(current_path)
                            if not prev_path:
                                logger.warning("No next frame found, stopping rollback.")
                                break
                            if prev_path in unknown_list:
                                logger.info(f"⚠️ Frame {prev_path} is marked as unknown, cannot skip it.")
                            else:
                                if prev_path in memory:
                                    prev_action_list = memory[prev_path]['action']
                                    if action in prev_action_list:
                                        logger.info(f"🛑 Frame {prev_path} already in memory, continue rollback.")
                                        current_path = prev_path  
                                        if missed_frames:
                                            logger.info(f"🔄 Found skateboarder again — recovering {len(missed_frames)} missed frames.")
                                            for missed_path in missed_frames:
                                                upload_memory(new_memory,missed_path,appearance,cur_action)
                                            missed_frames.clear()
                                        break
                                    else:
                                        prev_action_list.append(action)
                                        memory[prev_path]['action'] = prev_action_list
                                        logger.info(f"Update the action for {prev_path}")


                            logger.info(f"↩️  Roll forward, step {step+1}: {prev_path}")
                            frame_name = prev_path.split(".")[0][-3:]
                            # logger.info(f"[DEBUG] frame_name {frame_name}")
                            frame_evidence_dir = os.path.join(CROP_DIR, appearance)
                            # scorer
                            s_opt = False 
                            s_action = False
                            s_obj = False
                            action_result = -1
                            yolo_result = -1
                            # optical
                        
                            if action in ["skateboard"]:
                                run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                optical_result = check_speed(VID_NAME, frame_name, action)
                                s_opt = optical_result >= 1.0 # Always present
                            elif action in ["cart"]:
                                s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                if not action_result:
                                    run_grounding(prev_path, frame_name=frame_name, qs=f'Cart', appearance=appearance)
                                    s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                optical_result = -999
                                
                            elif action in ["bicycle", "car"]:
        
                                yolo_result = check_obj_confidence_yolo(image_path=prev_path,
                                            obj=action,
                                            model_path=f"{YOLO_WEIGHTS}",
                                            device="cuda")
                                s_obj = yolo_result >= 0.3
                                optical_result = -999
                                if action in ['bicycle'] and not s_obj:
                                    run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                    s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                    

                                if action == 'car':
                                    is_stable = check_car_speed(prev_path)
                                    if is_stable:
                                        # detect_flag = False
                                        s_obj = False
                                
                            elif action in ["running", "jumping", "fighting"]:
                                # if not detect_flag:
                                logger.info("Other postures")
                                run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                s_action,prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type='posture',prev_evidence=prev_evidence)
                                optical_result = check_speed(VID_NAME, frame_name, action)
                                s_opt = optical_result >= 1.0 # Always present
                            detect_flag = s_obj or s_action
                            if not detect_flag:
                                if action in ['skateboard']:
                                    optical_result = -999
                                    s_opt = "-"
                                else:
                                    detect_flag = s_opt
                            logger.info(f"=======frame {frame_name}========")
                            logger.info(f" Small-object score: {action_result}, anomalous: {s_action}")
                            logger.info(f"YOLO score: {yolo_result}, anomalous: {s_obj}")
                            logger.info(f"Optical-flow score: {optical_result:.3f}, anomalous: {s_opt}")
                            logger.info(f"Anomalous: {detect_flag}")
                            logger.info("=================================")


                            if detect_flag:
                                # === Save the backtracked frame information ===
                                if missed_frames:
                                    logger.info(f"🔄 Found {action} again — recovering {len(missed_frames)} missed frames.")
                                    for missed_path in missed_frames:
                                        upload_memory(new_memory,missed_path,appearance,cur_action)
                                    missed_frames.clear()
                                upload_memory(new_memory,prev_path,appearance,cur_action)
                                current_path = prev_path
                                fail_count = 0 

                            if not detect_flag:
                                fail_count += 1
                                missed_frames.append(prev_path)
                                logger.info(f"⚠️ No {action} in {prev_path} (fail streak {fail_count}/{max_fail_streak})")
                                current_path = prev_path

                                if fail_count >= max_fail_streak:
                                    logger.info(f"🛑 Consecutively failed {max_fail_streak} times. Stopping rollback.")
                                    break
                            


            # json.dump(dict(sorted(new_memory.items(), key=lambda x: x[0])), open(f"/path/to/your/peer_vad_workspace/result/{VID_NAME}/memory_{VID_NAME}_{VERSION}_original.json", "w"), indent=2)
            # usr(f"/path/to/your/peer_vad_workspace/result/{VID_NAME}/memory_{VID_NAME}_{VERSION}.json")
            
            
            
            # Start of the legacy code block:
            if usr_:
                if os.path.exists(f"{WORK_ROOT}/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"):
                    mem_path = f"{WORK_ROOT}/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"
                    save_p = f"{mode}_memory_{VID_NAME}_{VERSION}.json"

                else:
                    raise KeyError
                    mem_path = f"{WORK_ROOT}/result/{VID_NAME}/memory_{VID_NAME}_{VERSION}.json"
                clean_memory(mem_path, mode)
                logger.info(f"🚀 Start legacy code block for video {VID_NAME} at {log_file}")
                logger.info(f"Input folder: {INPUT_FOLDER}")
                logger.info(f"Crop dir: {CROP_DIR}")
                new_memory = json.load(open(f"{WORK_ROOT}/result/{VID_NAME}/{mode}_memory_{VID_NAME}_{VERSION}.json"))

                missed_frames = []  # Temporarily record these frame paths and recover them if the action is detected again later
                # memory = json.load(open(f"/path/to/your/peer_vad_workspace/ar_mem/ar_res_{VID_NAME}.json"))
                memory = usr(f"{WORK_ROOT}/result/{VID_NAME}/{mode}_memory_{VID_NAME}_{VERSION}.json", unknown_list)
                unknown_list = []
                retrived = set()
                
                for img_name in memory:
                    prev_evidence = None
                    img_path = os.path.join(INPUT_FOLDER, img_name)
                    logger.info(f"Processing: {img_path}")
                    frame_name = img_path.split(".")[0][-3:]
                    # if int(frame_name) < 150:
                    #     continue
                    behaviour_list = [memory[img_name]]
                    # 1️⃣ Check the accuracy of the current frame memory
                    for behaviour in behaviour_list:
                        fail_count = 0
                        # missed_frames.clear()
                        actions = [behaviour['action']]
                        max_fail_streak = get_tol(behaviour['length'])
                        start_frame = behaviour['start']
                        end_frame= behaviour['end']

                        detect_flag = False
                        for action in actions:
                            if action == 'unknown':
                                pass
                            #     action_key = 'unknown'
                            #     logger.info(f"Unknown action found in {img_name} in usr.")
                            #     appearance = 'anomaly'
                            #     cur_action, new_memory,_,_ = upload_memory(new_memory,img_name,appearance, action_key)
                            #     continue
                            else:
                                action_key = get_key(new_memory, action, fixed=True)
                            missed_frames.clear()
                            if detect_flag:
                                logger.info(f"Anomaly already detected in this frame, skipping further checks.")
                                continue
                            if action in ("skateboarding", "skating"):
                                action = "skateboard"
                            elif action in ("riding", "riding_bicycle", "cycling", 'motorcycle'):
                                action = "bicycle"
                            elif action in ("car"):
                                action = "car"
                            elif action in ("running", "jogging", "run", "lying", "jumping"):
                                action = "running"

                                
                            appearance = 'anomaly'
                            logger.info(f"Processing frame {frame_name} with action :{action}")
                            cur_action, new_memory,_,_ = upload_memory(new_memory,img_name,appearance, action_key, save_p)
                            # 2️⃣ Backtrack to earlier frames
                            rollback_frames = 200
                            current_path = img_path
                            for step in range(rollback_frames):
                                if current_path == start_frame:
                                    break
                                prev_path = find_last_frame(current_path)
                                if not prev_path:
                                    logger.warning("No previous frame found, stopping rollback.")
                                    break
                                
                                if prev_path in unknown_list:
                                    logger.info(f"⚠️ Frame {prev_path} is marked as unknown, cannot skip it.")
                                else:
                                    if prev_path in memory:
                                        prev_action_list = [memory[prev_path]['action']]
                                        if action in prev_action_list:
                                            logger.info(f"🛑 Frame {prev_path} already in memory, continue rollback.")
                                            current_path = prev_path 
                                            if missed_frames:
                                                logger.info(f"🔄 Found skateboarder again — recovering {len(missed_frames)} missed frames.")
                                                for missed_path in missed_frames:
                                                    upload_memory(new_memory,missed_path,appearance,cur_action,save_p)
                                                missed_frames.clear()
                                            break
                                        else:
                                            prev_action_list.append(action)
                                            logger.info(f"Update the action for {prev_path}")


                                logger.info(f"↩️  Rollback step {step+1}: {prev_path}")
                                frame_name = prev_path.split(".")[0][-3:]
                                # logger.info(f"[DEBUG] frame_name {frame_name}")
                                frame_evidence_dir = os.path.join(CROP_DIR, appearance)
                                if action in ["skateboard"]:
                                    run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                    # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                    detect_flag, prev_evidence, best_score = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                elif action in ["cart"]:
                                    s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                    if not action_result:
                                        run_grounding(prev_path, frame_name=frame_name, qs=f'Cart', appearance=appearance)
                                        s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                    optical_result = -999
                                    
                                elif action in ["bicycle", "car"]:
          
                                    yolo_result = check_obj_confidence_yolo(image_path=prev_path,
                                                obj=action,
                                                model_path=f"{YOLO_WEIGHTS}",
                                                device="cuda")
                                    s_obj = yolo_result >= 0.3
                                    optical_result = -999
                                    if action in ['bicycle'] and not s_obj:
                                        run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                        s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                      

                                    if action == 'car':
                                        is_stable = check_car_speed(prev_path)
                                        if is_stable:
                                            # detect_flag = False
                                            s_obj = False
                                    
                                elif action in ["running", "jumping", "fighting"]:
                                    result = check_speed(VID_NAME, frame_name, action)
                                    detect_flag = result >= 1.0
                                    if not detect_flag and result > 0:
                                        logger.info("The person may not be running; check other postures")
                                        run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                        # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                        detect_flag,prev_evidence,best_score = check_dino_result(frame_evidence_dir, frame_name, check_type='posture',prev_evidence=prev_evidence)
                                if detect_flag:
                                    # === Save the backtracked frame information ===
                                    if missed_frames:
                                        logger.info(f"🔄 Found {action} again — recovering {len(missed_frames)} missed frames.")
                                        for missed_path in missed_frames:
                                            upload_memory(new_memory,missed_path,appearance,cur_action,save_p)
                                        missed_frames.clear()
                                    _, _, stop,_ = upload_memory(new_memory,prev_path,appearance,cur_action,save_p)
                                    if stop:
                                        break
                                    current_path = prev_path
                                    fail_count = 0  

                                if not detect_flag:
                                    fail_count += 1
                                    missed_frames.append(prev_path)
                                    logger.info(f"⚠️ No {action} in {prev_path} (fail streak {fail_count}/{max_fail_streak})")
                                    current_path = prev_path

                                    if fail_count >= max_fail_streak:
                                        logger.info(f"🛑 Consecutively failed {max_fail_streak} times. Stopping rollback.")
                                        break

                            # Roll forward
                            missed_frames.clear()
                            current_path = img_path
                            fail_count = 0
                            for step in range(rollback_frames):
                                if current_path == end_frame:
                                    break
                                prev_path = find_next_frame(current_path)
                                if not prev_path:
                                    logger.warning("No next frame found, stopping rollback.")
                                    break
                                if prev_path in unknown_list:
                                    logger.info(f"⚠️ Frame {prev_path} is marked as unknown, cannot skip it.")
                                else:
                                    if prev_path in memory:
                                        prev_action_list = [memory[prev_path]['action']]
                                        if action in prev_action_list:
                                            logger.info(f"🛑 Frame {prev_path} already in memory, continue rollback.")
                                            current_path = prev_path 
                                            if missed_frames:
                                                logger.info(f"🔄 Found skateboarder again — recovering {len(missed_frames)} missed frames.")
                                                for missed_path in missed_frames:
                                                    upload_memory(new_memory,missed_path,appearance,cur_action,save_p)
                                                missed_frames.clear()
                                            break
                                        else:
                                            prev_action_list.append(action)
                                            memory[prev_path]['action'] = prev_action_list
                                            logger.info(f"Update the action for {prev_path}")


                                logger.info(f"↩️  Rollback step {step+1}: {prev_path}")
                                frame_name = prev_path.split(".")[0][-3:]
                                # logger.info(f"[DEBUG] frame_name {frame_name}")
                                frame_evidence_dir = os.path.join(CROP_DIR, appearance)
                                if action in ["skateboard"]:
                                    run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                    # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                    detect_flag, prev_evidence, best_score = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)

                                elif action in ["cart"]:
                                    s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                    if not action_result:
                                        run_grounding(prev_path, frame_name=frame_name, qs=f'Cart', appearance=appearance)
                                        s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                    optical_result = -999
                                    

                                elif action in ["bicycle", "car"]:
          
                                    yolo_result = check_obj_confidence_yolo(image_path=prev_path,
                                                obj=action,
                                                model_path=f"{YOLO_WEIGHTS}",
                                                device="cuda")
                                    s_obj = yolo_result >= 0.3
                                    optical_result = -999
                                    if action in ['bicycle'] and not s_obj:
                                        run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                        s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                      

                                    if action == 'car':
                                        is_stable = check_car_speed(prev_path)
                                        if is_stable:
                                            # detect_flag = False
                                            s_obj = False
                                    
                                    
                                elif action in ["running", "jumping", "fighting"]:
                                    result = check_speed(VID_NAME, frame_name, action)
                                    detect_flag = result >= 1.0
                                    if not detect_flag and result > 0:
                                        logger.info("The person may not be running; check other postures")
                                        run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                        # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                        detect_flag, _ ,_= check_dino_result(frame_evidence_dir, frame_name, check_type='posture')
                                retrived.add(prev_path)
                                if detect_flag:
                                    # === Save the backtracked frame information ===
                                    if missed_frames:
                                        logger.info(f"🔄 Found {action} again — recovering {len(missed_frames)} missed frames.")
                                        for missed_path in missed_frames:
                                            upload_memory(new_memory,missed_path,appearance,cur_action,save_p)
                                        missed_frames.clear()
                                    upload_memory(new_memory,prev_path,appearance,cur_action,save_p)
                                    current_path = prev_path
                                    fail_count = 0 

                                if not detect_flag:
                                    fail_count += 1
                                    missed_frames.append(prev_path)
                                    logger.info(f"⚠️ No {action} in {prev_path} (fail streak {fail_count}/{max_fail_streak})")
                                    current_path = prev_path

                                    if fail_count >= max_fail_streak:
                                        logger.info(f"🛑 Consecutively failed {max_fail_streak} times. Stopping rollback.")
                                        break

            end_time = time.time()
            duration = end_time - start_time
            logger.info(f"End Time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            logger.info(f"Execution finished; total time: {duration:.2f} seconds")

            auc_pred, auc_smooth_pred, auc_pred2, auc_smooth_pred2 = evaluate_video(VID_NAME, duration, mode)
            new_row = pd.DataFrame([{
                "vid_name": VID_NAME,
                "auc_pred": auc_pred,
                "auc_smooth_pred": auc_smooth_pred,
                "auc_pred2": auc_pred2,
                "auc_smooth_pred2": auc_smooth_pred2

            }])
            vid_df = pd.concat([vid_df, new_row], ignore_index=True)
            vid_df = vid_df.sort_values(by="vid_name").reset_index(drop=True)
            vid_df.to_csv(metrics_path, index=False)  
        except KeyboardInterrupt:
            print(f"🛑 Manual interruption detected (KeyboardInterrupt). Processing did not continue for video {VID_NAME}.")
            original_mem = f"{WORK_ROOT}/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"
            if os.path.exists(original_mem):
                os.remove(original_mem)
                print(f"🗑️ Deleted: {original_mem}")
            else:
                print(f"No {original_mem}")

            raise ValueError
        except Exception as e:
            print(f"⚠️ Processing failed for {VID_NAME}. Error details follow:")
            traceback.print_exc()  # ✅ Print the complete traceback (including files and line numbers)
            # Get the complete error traceback
            original_mem = f"{WORK_ROOT}/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"

            error_message = traceback.format_exc()
            # Send an email notification
            # send_email(f"An error occurred while processing {VID_NAME}!\n\nError details follow:\n{error_message}")
            time.sleep(30)


