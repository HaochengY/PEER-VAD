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
    对单张图片进行视觉问答（不计算概率，只输出模型回答）
    Args:
        model: 已加载的 Qwen2-VL 模型
        processor: 对应的 Qwen2VLProcessor
        image_path: 图片路径
        question: 提问内容
        lang: 'en' 或 'zh'
        device: 运行设备
        max_new_tokens: 输出token数上限
    Returns:
        str: 模型回答文本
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
    """构造模型输入消息"""
    if lang == "zh":
        instr = "你必须只回答 Yes 或 No，不要输出其他任何内容。"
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
    """只取最后一个 token 的 logits"""
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.logits[:, -1, :]


def append_token(inputs, token_id):
    """在输入序列后追加一个 token"""
    device = inputs["input_ids"].device
    new_id = torch.tensor([[token_id]], device=device, dtype=inputs["input_ids"].dtype)
    new_mask = torch.ones((1, 1), device=device, dtype=inputs["attention_mask"].dtype)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], new_id], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], new_mask], dim=1)
    return inputs


def seq_logprob(model, tokenizer, base_inputs, text):
    """计算序列的 log 概率"""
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
    """主函数：单张图片的 Yes/No 概率与回答"""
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
    将两张图片统一 resize 到固定大小后拼接，调用大模型判断是否为同一人。

    Args:
        resize_to (tuple[int,int]): 统一尺寸，如 (512,512)
    """
    # --- 读取图片并统一尺寸 ---
    if not os.path.exists(img1_path):
        print(f"❌ File not found: {img1_path}")
        return 0
    if not os.path.exists(img2_path):
        print(f"❌ File not found: {img2_path}")
        return 0
    base_dir = os.path.dirname(os.path.dirname(img1_path))  # 到 crop/01_0055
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

    # ✅ 确保目录存在（而不是文件）
    # os.makedirs(os.path.dirname(save_json_path), exist_ok=True)

    # ✅ 如果文件不存在，则初始化为空字典
    if os.path.exists(save_json_path):
        with open(save_json_path, "r") as f:
            cache = json.load(f)
    else:
        cache = {}

    if save_name in cache:
        similarity = cache[save_name]['similarity']
        logger.info(f"[compare faces] 直接读取 {save_json_path} 得到相似度{similarity}")
        logger.debug(f"[compare faces]{os.path.basename(img1_path)} vs {os.path.basename(img2_path)} → confidence={similarity:.3f}")
        
        return similarity

    else:
        # 这里可以写入新值或其他逻辑
        # --- 拼接 ---
        w, h = resize_to
        concat = Image.new("RGB", (w * 2, h))
        concat.paste(img1, (0, 0))
        concat.paste(img2, (w, 0))

        # --- 临时保存 ---
        # tmp_path = "/data0/data/yhc/new_folder/selfmodify/debug_exp/concat_pair.jpg"
        concat.save(save_path)

        # --- 调用大模型 ---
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
            dst = os.path.join(frame_evidence_dir, img_name)  # 可以换成其他目标路径
            try:
                shutil.copy(src, dst)
                logger.debug(f"Copied cached image: {src} → {dst}")
            except Exception as e:
                logger.error(f"❌ Failed to copy {img_name}: {e}")
        return
    logger.info(f"No cached crop from {tmp_frame_evidence_dir}.")
    
    logger.info(f"Running with question:{qs}")
    cmd = GROUNDING_CMD_TEMPLATE.format(img_path=img_path, qs=qs, save_name=os.path.join(tmp_frame_evidence_dir, f"{frame_name}"))
    dino_start_time = time.time()
    os.system(cmd)
    STATS["INVOKE_DINO"] += 1
    STATS["DINO_TIME"] += (time.time() - dino_start_time)

    for file in os.listdir(tmp_frame_evidence_dir):
        if file.startswith(frame_name):
            cached_img.append(file)
    if len(cached_img) > 0:
        logger.info(f"Generate {len(cached_img)} crop: {tmp_frame_evidence_dir}.")
        for img_name in cached_img:
            src = os.path.join(tmp_frame_evidence_dir, img_name)
            dst = os.path.join(frame_evidence_dir, img_name)  # 可以换成其他目标路径
            try:
                shutil.copy(src, dst)
                logger.info(f"Copied cached image: {src} → {dst}")
            except Exception as e:
                logger.error(f"❌ Failed to copy {img_name}: {e}")
        return

def find_last_frame(img_path):
    """找到上一帧文件路径"""
    folder, name = os.path.split(img_path)
    stem, ext = os.path.splitext(name)
    prev = int(stem) - 1
    prev_path = os.path.join(folder, f"{prev:03d}{ext}")
    return prev_path if os.path.exists(prev_path) else None

def find_next_frame(img_path):
    """找到上一帧文件路径"""
    folder, name = os.path.split(img_path)
    stem, ext = os.path.splitext(name)
    prev = int(stem) + 1
    prev_path = os.path.join(folder, f"{prev:03d}{ext}")
    return prev_path if os.path.exists(prev_path) else None

def check_skateboard(model, processor, img_path, prev_evidence):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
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
                logger.info(f"[check_skateboard]如果不考虑相似度，他的得分是{confidence}")
        # cache_path = img_path.replace("anomaly", "cache/person")
        logger.info(f"[check_skateboard] Confidence of finding {qs} is {confidence}(with similarity {similarity})")
        if confidence > 0.7:
            return confidence, confidence
    return 0, confidence

def check_yhc_skateboard(model, processor, img_path, prev_evidence):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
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
                logger.info(f"[check_skateboard]如果不考虑相似度，他的得分是{confidence}")
        # cache_path = img_path.replace("anomaly", "cache/person")
        logger.info(f"[check_skateboard] Confidence of finding {qs} is {confidence}(with similarity {similarity})")
        if confidence > 0.7:
            return confidence, confidence
    return 0, confidence
def check_posture(model, processor, img_path, prev_evidence):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """

    for post in ['fighting', 'jumping', 'kicking']:
        question = f"Is the person in this image {post}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
        confidence = float(result['Yes'])
        similarity = -1
        if prev_evidence:
            similarity = compare_two_faces(model, tokenizer, processor, img_path, prev_evidence)
            if similarity < 0.6:
                logger.info(f"[check_{post}]如果不考虑相似度，他的得分是{confidence}")
        logger.info(f"[check_{post}] Confidence of abnormal is {confidence}(with similarity {similarity})")

        # logger.info(f"[check_{post}] Confidence of finding runner in {img_path} is {confidence}")
        if confidence > 0.6:
            return confidence, confidence, post
    return 0, confidence, None

def check_yhc(model, processor, img_path, question):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
    confidence = float(result['Yes'])
    return confidence
def check_bicycle(model, processor, img_path):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    question = "Is the person in this image riding a bicycle?"
    result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, lang="en")
    confidence = float(result['Yes'])
    logger.info(f"[check_bicycle] Confidence of finding bicycle in {img_path} is {confidence}")
    return confidence


def check_cart(model, processor, img_path, prev_evidence):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    confidence = 0.0
    similarity = 1
    # if prev_evidence:
    #     similarity = compare_two_faces(model, tokenizer, processor, img_path, prev_evidence)
    #     if similarity < 0.6:
    #         logger.info(f"[check_cart]如果不考虑相似度，他的得分是{confidence}")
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


# ==================== 工具函数 ==================== #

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
            logger.info(f"直接从{anomaly_cache_path}中读取到{evidence_path}的{check_type}异常分为{score}")
        except:
            logger.info(f"{anomaly_cache_path}中不存在{evidence_path}的{check_type}异常分")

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
                    sort_keys=True  # ✅ 按键排序
                )
            logger.info(f"{evidence_path}的{check_type}异常分为{score}储存到{anomaly_cache_path}")

            
        scores[evidence_path] = score
        normal_scores[evidence_path] = score_
        logger.info(f"[check_{check_type}] {evidence_path} → score={score:.4f}")
    valid_scores = {p: s for p, s in scores.items() if s >= ts}

    if not valid_scores:
        logger.info(f"[check_{check_type}] ❌ No valid evidence found for {img_name}")
        # 删除所有低分文件
        # for p in evidence_list:
        #     if os.path.exists(p):
        #         os.remove(p)
                # logger.info(f"[check_{check_type}] 🗑️ Deleted low-score evidence: {p}")
        return False, prev_evidence, 0
    # 找到分数最高的候选
    best_path = max(valid_scores, key=valid_scores.get)
    best_score = valid_scores[best_path]

    logger.info(f"[check_{check_type}] 🏆 Best abnormal evidence: {best_path} (score={best_score:.4f})")
    # score_ = 1 - check_walking(model, processor, best_path)

    # logger.info(f"[check_{check_type}] 🏆 Best normal evidence: {best_path} (score={score_:.4f})")

    # 将最高分样本重命名为标准名
    final_path = os.path.join(frame_evidence_dir, f"{img_name}.jpg")
    # shutil.move(best_path, final_path)
    logger.info(f"[check_{check_type}] ✅ Found, and saved best evidence as {best_path}")
    # 删除其余（包括低分和其他高分但非最佳的）
    # for p in evidence_list:
    #     if p != best_path and os.path.exists(p):
    #         os.remove(p)
            # logger.info(f"[check_{check_type}] 🗑️ Deleted non-best evidence: {p}")
    return True, best_path, best_score

from ultralytics import YOLO
import torch
def check_car_speed(image_path):
    speed_dict_org = json.load(open("/data0/data/yhc/new_folder/selfmodify/all_z_speed_2.json"))
    key = f"{image_path[-15:-8]}_{image_path[-7:-4]}.jpg"
    car_speed = max(speed_dict_org[key]['car'], speed_dict_org[key]['motorcycle'], speed_dict_org[key]['bicycle'], speed_dict_org[key]['truck'])
    if car_speed < 0.15:
        logger.info(f"[checking_car_speed] 图中车的速度是{car_speed}，小于0.5，是静止车辆")
        return True
    else:
        logger.info(f"[checking_car_speed] 图中车的速度是{car_speed}，大于0.5，是移动的车辆")
        return False


def check_obj_confidence_yolo(image_path, obj, model_path="/data0/data/yhc/models/yolov8n.pt", device="cuda"):
    if obj == "car":
        obj_list = ["car", "truck", "bus"]
    elif obj == "bicycle":
        obj_list = ["bicycle", "motorcycle"]
    model = YOLO(model_path)
    model.to(device)

    # 执行推理
    results = model(image_path, verbose=False)
    if len(results) == 0 or len(results[0].boxes) == 0:
        return 0.0

    r = results[0]
    boxes = r.boxes
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    names = r.names
    # YOLO 模型类别映射
    # 检查类别合法性
    for obj in obj_list:
        if obj not in names.values():
            raise ValueError(f"❌ 目标 '{obj}' 不在模型类别中。可选类别包括: {list(names.values())[:10]} ...")

    # 收集所有目标类别对应的置信度
    all_obj_confs = []
    for obj in obj_list:
        obj_id = [k for k, v in names.items() if v == obj][0]
        obj_confs = [float(conf) for conf, cid in zip(confs, cls_ids) if cid == obj_id]
        all_obj_confs.extend(obj_confs)

    # 若检测到了任意目标
    if all_obj_confs:
        max_conf = round(max(all_obj_confs), 4)
        logger.info(f"[check_obj_confidence_yolo] ✅ {image_path} detected one of {obj_list} with max_conf = {max_conf:.4f}")
        save_dir = f"{CROP_DIR}/anomaly"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, os.path.basename(image_path))
        r.save(save_path)
        if logger:
            logger.info(f"[check_obj_confidence_yolo] 🖼️ 保存检测图像至: {save_path}")

        return max_conf

    # 若未检测到任何目标，打印检测到的类别及其置信度
    logger.debug(f"⚠️ 未检测到目标 {obj_list} in {image_path}")
    detected = {}
    for cid, conf in zip(cls_ids, confs):
        cname = names.get(cid, f"id_{cid}")
        detected.setdefault(cname, []).append(float(conf))
    msg = "🔍 检测到的类别如下：\n"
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

    # 计算IOU
    def iou(a, b):
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union > 0 else 0.0

    # 建立帧集合
    frame_sets = {k: extract_frames(v) for k, v in new_memory.items()}
    # 两两计算IoU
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
        logger.info(f"删除过短异常以及高重叠异常{item}")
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
                logger.info(f"事件统计：{counts}")


                # 1️⃣ 按类别前缀聚合
                merged = defaultdict(int)
                for key, val in counts.items():
                    base = key.split("_")[0]
                    merged[base] += val

                # 2️⃣ 计算比例
                total_events = sum(merged.values())
                ratios = {
                    k: (v / total_events if total_events > 0 else 0)
                    for k, v in merged.items()
                }

                # 3️⃣ 找出占比 > 40% 的类别
                high_ratio_classes = [k for k, r in ratios.items() if r > 0.4]

                logger.info(f"\n聚合后统计：{dict(merged)}")
                logger.info(f"占比超过 40% 的类别：{high_ratio_classes}")

                # 4️⃣ 构建 filter 子字典（保留原始 key 中属于这些大类的）
                key_list = [k for k in counts.keys() if k.split("_")[0] in high_ratio_classes]
                filtered = {k: new_memory[k] for k in key_list if k in new_memory}
                # print(f"\n✅ 筛选出的子字典 filtered{filtered}")

            except Exception as e:
                print("⚠️ 聚合与筛选失败！详细错误如下：")
                traceback.print_exc()
        elif mode == 'max':
            try:
                logger.info(f"事件统计：{counts}")

                # 1️⃣ 按前缀聚合（xxx_1, xxx_2 → xxx）
                merged = defaultdict(int)
                for key, val in counts.items():
                    base = key.split("_")[0]
                    merged[base] += val

                logger.info(f"聚合后统计：{dict(merged)}")

                # 2️⃣ 找出数量最多的类别（只选一个）
                max_class = max(merged, key=merged.get)
                logger.info(f"选择的最大类别：{max_class}")

                # 3️⃣ 从原始 key 中筛出属于这个类的所有 key
                key_list = [k for k in counts.keys() if k.split("_")[0] == max_class]

                # 4️⃣ 构造 filtered 子字典
                filtered = {k: new_memory[k] for k in key_list if k in new_memory}
            except Exception as e:
                logger.error(f"统计处理出错：{e}")
    else:
        print("⚠️ counts 为空，未检测到异常事件。")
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
        # 路径定义
        df_path = f"/data0/data/yhc/new_folder/selfmodify/df_dict/{vid_name}.csv"
        if not mode:
            json_path = f"/data0/data/yhc/new_folder/selfmodify/result/{vid_name}/original_memory_{vid_name}_{VERSION}.json"
        else:
            json_path = f"/data0/data/yhc/new_folder/selfmodify/result/{vid_name}/{mode}_memory_{vid_name}_{VERSION}.json"

        out_dir = f"/data0/data/yhc/new_folder/selfmodify/result/{vid_name}"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"metrics_{VERSION}.txt")

        # 1️⃣ 读取数据
        df = pd.read_csv(df_path)
        res = json.load(open(json_path))
        # anomaly = list(res.keys())[0]
        pred = []
        for k,v in res.items():
            pred.extend(v['period'])
        pred = sorted(list(set(pred)))

        # 2️⃣ 提取 pred2 对应帧
        pred_files = []
        for p in pred:
            parts = p.split("/")
            vid = parts[-2]      
            frame = parts[-1]   
            formatted = f"{vid}_{frame}"  
            pred_files.append(formatted)

        df["pred2"] = df["frame"].apply(lambda x: 1 if x in pred_files else 0)

        # 3️⃣ 转换类型
        for col in ["label", "pred", "pred2"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # === 4️⃣ 计算 AUC ===
        try:
            auc_pred = roc_auc_score(df["label"], df["pred"])
        except Exception as e:
            print(f"⚠️ AUC_pred 计算失败：{e}")
            auc_pred = 0

        try:
            auc_pred2 = roc_auc_score(df["label"], df["pred2"])
        except Exception as e:
            print(f"⚠️ AUC_pred2 计算失败：{e}")
            auc_pred2 = 0

        # === 5️⃣ 计算混淆矩阵 ===
        try:
            cm_pred = confusion_matrix(df["label"], (df["pred"] >= 0.5).astype(int))
        except Exception as e:
            print(f"⚠️ cm_pred 计算失败：{e}")
            cm_pred = None

        try:
            cm_pred2 = confusion_matrix(df["label"], df["pred2"])
        except Exception as e:
            print(f"⚠️ cm_pred2 计算失败：{e}")
            cm_pred2 = None

        # === 6️⃣ 分类报告 ===
        try:
            report_pred = classification_report(
                df["label"],
                (df["pred"] >= 0.5).astype(int),
                digits=4,
                zero_division=0
            )
        except Exception as e:
            print(f"⚠️ report_pred 计算失败：{e}")
            report_pred = None

        try:
            report_pred2 = classification_report(
                df["label"],
                df["pred2"],
                digits=4,
                zero_division=0
            )
        except Exception as e:
            print(f"⚠️ report_pred2 计算失败：{e}")
            report_pred2 = None
        try:
            # --- 原始分数 ---
            raw_pred = df["pred"].astype(float)
            raw_pred2 = df["pred2"].astype(float)
            # --- 指数加权平滑 (EWMA) ---
            smooth_pred = raw_pred.ewm(span=10, adjust=True).mean()
            smooth_pred2 = raw_pred2.ewm(span=10, adjust=True).mean()
        # --- 计算 AUC ---
            auc_smooth_pred = roc_auc_score(df["label"], smooth_pred)
            auc_smooth_pred2 = roc_auc_score(df["label"], smooth_pred2)
        except Exception as e:
            print(f"⚠️ Smooth AUC 计算失败：{e}")
        # 6️⃣ 写出结果
        with open(out_path, "w") as f:
            f.write(f"📊 Evaluation for {vid_name}\n")
            f.write(f"🕒 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f'调用LLM: {STATS["INVOKE_LLM"]} 次，耗时 {STATS["LLM_TIME"]:.2f}s，平均耗时 {STATS["LLM_TIME"]/STATS["INVOKE_LLM"] if STATS["INVOKE_LLM"] else 0:.2f}s\n')
            f.write(f'调用GroundingDINO: {STATS["INVOKE_DINO"]} 次，耗时 {STATS["DINO_TIME"]:.2f}s，平均耗时 {STATS["DINO_TIME"]/STATS["INVOKE_DINO"] if STATS["INVOKE_DINO"] else 0:.2f}s\n')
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
    更新 memory：
    - 如果与上一个片段连续 → 合并后删除后段；
    - 否则 → 启动新的 action_n。
    """
    if not new_memory:
        new_memory = {}
    stop = False
    # 如果不存在，初始化该 action
    if action not in new_memory:
        new_memory[action] = {"period": [img_name]}
        logger.info(f"首次创建 {action} -> {img_name}")
    else:
        if img_name not in new_memory[action]["period"]:
            new_memory[action]["period"].append(img_name)
            new_memory[action]["period"].sort(
                key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
            )
            logger.info(f"连续帧加入 {img_name} -> {action}")
        else:
            stop = True
    key = action

    # 检查是否能与上一个 action 合并（例如 action="bicycle_2"）
    if "_" in action:
        base, idx = action.rsplit("_", 1)
        if idx.isdigit() and int(idx) > 1:
            prev_key = f"{base}_{int(idx) - 1}"
            if prev_key in new_memory:
                last_frame_prev = float(find_last_frame(new_memory[prev_key]["period"][-1])[-7:-4])
                first_frame_curr = float(find_last_frame(new_memory[action]["period"][0])[-7:-4])

                
                if last_frame_prev is not None and first_frame_curr <= last_frame_prev + 1:
                    logger.info(f"🔗 检测到连续: 合并 {prev_key} + {action}")
                    new_memory[prev_key]["period"].extend(new_memory[action]["period"])
                    new_memory[prev_key]["period"] = list(dict.fromkeys(new_memory[prev_key]["period"]))
                    new_memory[prev_key]["period"].sort(
                        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
                    )
                    del new_memory[action] 
                    key = prev_key
                    stop = True

    # 保存
    save_dir = f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}"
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
    logger.info(f"Memory 保存成功: {os.path.basename(img_name)}{save_path}")
    length = len(new_memory[key]["period"])
    tol = get_tol(length)
    return key, new_memory, stop, tol

def setup_logger(vid_name):
    log_dir = f"/data0/data/yhc/new_folder/selfmodify/result/{vid_name}/logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{vid_name}_{VERSION}.log")
    # 如果文件已存在，则删除旧日志
    if os.path.exists(log_file):
        os.remove(log_file)
    # 创建独立 logger
    logger = logging.getLogger(vid_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # 避免重复打印

    # 清空旧 handler
    if logger.hasHandlers():
        logger.handlers.clear()

    # 文件日志
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    # 控制台日志
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(sh)

    return logger, log_file

def check_speed(vid_name, frame_name, action):
    key_name = f"{vid_name}_{frame_name}.jpg"
    if action in ["running", "jumping", "fighting"]:
        speed_dict = json.load(open("/data0/data/yhc/new_folder/selfmodify/raft_zscore_speed_smoothed.json"))
        speed = speed_dict.get(key_name, 0.0)
        logger.info(f"[check_speed] Speed for {key_name} is {speed}")
        return speed 

    elif action in ['skateboard']:
        speed_dict = json.load(open("/data0/data/yhc/new_folder/selfmodify/all_z_speed_2.json"))
        return max(speed_dict[key_name]['motorcycle'], 0)




def usr(memory_path):
    new_memory = json.load(open(memory_path))
    categories = sorted({k.split("_")[0] for k in new_memory.keys()})

    results = []  # 最终输出列表，每个元素是一个 dict

    for cate in categories:
        # 筛出当前类别的片段
        items = {k: v for k, v in new_memory.items() if k.startswith(cate)}

        # 提取每段起止帧号
        periods = []
        for k, v in items.items():
            start = int(re.search(r'(\d+)\.jpg$', v['period'][0]).group(1))
            end = int(re.search(r'(\d+)\.jpg$', v['period'][-1]).group(1))
            periods.append((k, start, end))

        # 按起点排序
        periods.sort(key=lambda x: x[1])

        # 遍历相邻段，计算空白区间与最长邻居
        for i in range(len(periods) - 1):
            _, prev_start, prev_end = periods[i]
            _, next_start, next_end = periods[i + 1]

            blank_start = prev_end + 1
            blank_end = next_start - 1
            if blank_start > blank_end:
                continue  # 没有空白段

            left_len = prev_end - prev_start + 1
            right_len = next_end - next_start + 1
            max_len = max(left_len, right_len)

            results.append({
                "type": cate,
                "period": (blank_start, blank_end),
                "mid_frame": f"/data1/yhc/dataset/shanghaitech/testing/frames/{VID_NAME}/{int((blank_start+blank_end)/2):03d}.jpg" ,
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
                    'start':f"/data1/yhc/dataset/shanghaitech/testing/frames/{VID_NAME}/{blank_start:03d}.jpg",
                    'end':f"/data1/yhc/dataset/shanghaitech/testing/frames/{VID_NAME}/{blank_end:03d}.jpg"}
        logger.info(f"正在处理潜在异常点{key},异常动作{action},空白始末节点:{blank_start}~{blank_end}")
    return res


import smtplib
from email.mime.text import MIMEText
import traceback  # 用于获取错误堆栈信息

def send_email(content="你好，这是一封来自Python的测试邮件。"):
    sender = "2295139147@qq.com"
    password = "aecmurmkybbcdjig"   # QQ邮箱生成的授权码
    receiver = sender

    msg = MIMEText(content, "plain", "utf-8")
    msg["Subject"] = "脚本运行异常通知"
    msg["From"] = sender
    msg["To"] = receiver

    try:
        server = smtplib.SMTP_SSL("smtp.qq.com", 465)
        server.login(sender, password)
        server.sendmail(sender, [receiver], msg.as_string())
        server.quit()
        print("✅ 邮件发送成功！")
    except Exception as e:
        print(f"❌ 邮件发送失败：{e}")


if __name__ == "__main__":
    VERSION = 'v9'
    mode = 'max'
    # model_name = "Qwen/Qwen2-VL-7B-Instruct"
    model_name = "/data0/data/yhc/paper_fuxian/AnomalyRuler/get_data/Qwen2-VL-7B"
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
    # ans = check_yhc(model, processor, "/data0/data/yhc/new_folder/selfmodify/debug_exp/yhc_same.jpg","Please carefully compare whether these two people depict the **same person**.")
    # print(ans)
    # ==== 全局路径配置 ====
    GROUNDING_CMD_TEMPLATE = (
        "export PYTHONPATH=$PYTHONPATH:/data0/data/yhc/paper_fuxian/GroundingDINO && "
        "MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0,1,2 "
        "/data0/data/yhc/miniconda3/envs/dino_cuda11/bin/python "
        "/data0/data/yhc/paper_fuxian/GroundingDINO/demo/inference_on_a_image.py "
        "-c /data0/data/yhc/paper_fuxian/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py "
        "-p /data0/data/yhc/paper_fuxian/GroundingDINO/weights/groundingdino_swint_ogc.pth "
        "-i '{img_path}' "
        "-o '/data0/data/yhc/new_folder/selfmodify/GroundingDINOresult' "
        "-t '{qs}' "
        "-n '{save_name}' "

    )
    metrics_path = f"/data0/data/yhc/new_folder/selfmodify/result/overall_metrics_{VERSION}.csv"

    # 如果文件存在就读取，否则新建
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
            CROP_DIR = f"/data0/data/yhc/new_folder/selfmodify/GroundingDINOresult/crop/{VID_NAME}"
            INPUT_FOLDER = f"/data1/yhc/dataset/shanghaitech/testing/frames/{VID_NAME}"

            # ==== 初始化日志 ====
            # 独立 logger
            logger,log_file = setup_logger(VID_NAME)

            logger.info(f"🚀 Start processing video {VID_NAME} at {log_file}")
            start_time = time.time()
            logger.info(f"Start Time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

            logger.info(f"Input folder: {INPUT_FOLDER}")
            logger.info(f"Crop dir: {CROP_DIR}")

            new_memory = {}

            max_fail_streak = 3  # 允许连续3次失败
            missed_frames = []  # 临时记录这几帧路径，若之后又检测到就补回
            memory = json.load(open(f"/data0/data/yhc/new_folder/selfmodify/ar_mem_3/ar_res_{VID_NAME}.json"))

            unknown_list = []
            retrived = set()
            if os.path.exists(f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"):
                mmg_finished = True
                logger.info("mmg已完成，直接进入usr")
            else:
                mmg_finished = False

            if mmg and not mmg_finished:
                for img_name in memory.keys():
                    prev_evidence = None
                    img_path = os.path.join(INPUT_FOLDER, img_name)
                    logger.info(f"Processing: {img_path}")
                    frame_name = img_path.split(".")[0][-3:]
                    behaviour = memory[img_name]
                    # 1️⃣ 检测当前帧memory准确性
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
                        # 2️⃣ 向后回溯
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
                                        logger.info(f"更新 {prev_path} action")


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
                                s_opt = optical_result >= 1.0 # 恒
                            elif action in ["cart"]:
                                s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                if not action_result:
                                    run_grounding(prev_path, frame_name=frame_name, qs=f'Cart', appearance=appearance)
                                    s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                optical_result = -999
                                
                            elif action in ["bicycle", "car"]:
        
                                yolo_result = check_obj_confidence_yolo(image_path=prev_path,
                                            obj=action,
                                            model_path="/data0/data/yhc/new_folder/methods/RAFT/yolov10l.pt",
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
                                # logger.info("其他姿势")
                                run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                s_action,prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type='posture',prev_evidence=prev_evidence)
                            
                                optical_result = check_speed(VID_NAME, frame_name, action)
                                s_opt = optical_result >= 1.0 # 恒存在
                            detect_flag = s_obj or s_action
                            if not detect_flag:
                                if action in ['skateboard']:
                                    optical_result = -999
                                    s_opt = "-"
                                else:
                                    detect_flag = s_opt

                            logger.info(f"=======frame {frame_name}========")
                            logger.info(f" 小物体得分:{action_result},是否异常:{s_action}")
                            logger.info(f"YOLO得分:{yolo_result},是否异常:{s_obj}")
                            logger.info(f"光流得分:{optical_result:.3f},是否异常:{s_opt}")
                            logger.info(f"是否异常:{detect_flag}")
                            logger.info("=================================")

                            if detect_flag:
                                # === 保存回溯帧信息 ===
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

                        # 向前滚      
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
                                        logger.info(f"更新 {prev_path} action")


                            logger.info(f"↩️  向前滚 step {step+1}: {prev_path}")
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
                                s_opt = optical_result >= 1.0 # 恒存在
                            elif action in ["cart"]:
                                s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                if not action_result:
                                    run_grounding(prev_path, frame_name=frame_name, qs=f'Cart', appearance=appearance)
                                    s_action, prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type=action, prev_evidence=prev_evidence)
                                optical_result = -999
                                
                            elif action in ["bicycle", "car"]:
        
                                yolo_result = check_obj_confidence_yolo(image_path=prev_path,
                                            obj=action,
                                            model_path="/data0/data/yhc/new_folder/methods/RAFT/yolov10l.pt",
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
                                logger.info("其他姿势")
                                run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                s_action,prev_evidence, action_result = check_dino_result(frame_evidence_dir, frame_name, check_type='posture',prev_evidence=prev_evidence)
                                optical_result = check_speed(VID_NAME, frame_name, action)
                                s_opt = optical_result >= 1.0 # 恒存在
                            detect_flag = s_obj or s_action
                            if not detect_flag:
                                if action in ['skateboard']:
                                    optical_result = -999
                                    s_opt = "-"
                                else:
                                    detect_flag = s_opt
                            logger.info(f"=======frame {frame_name}========")
                            logger.info(f" 小物体得分:{action_result},是否异常:{s_action}")
                            logger.info(f"YOLO得分:{yolo_result},是否异常:{s_obj}")
                            logger.info(f"光流得分:{optical_result:.3f},是否异常:{s_opt}")
                            logger.info(f"是否异常:{detect_flag}")
                            logger.info("=================================")


                            if detect_flag:
                                # === 保存回溯帧信息 ===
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
                            


            # json.dump(dict(sorted(new_memory.items(), key=lambda x: x[0])), open(f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/memory_{VID_NAME}_{VERSION}_original.json", "w"), indent=2)
            # usr(f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/memory_{VID_NAME}_{VERSION}.json")
            
            
            
            # 屎山代码开始：
            if usr_:
                if os.path.exists(f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"):
                    mem_path = f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"
                    save_p = f"{mode}_memory_{VID_NAME}_{VERSION}.json"

                else:
                    raise KeyError
                    mem_path = f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/memory_{VID_NAME}_{VERSION}.json"
                clean_memory(mem_path, mode)
                logger.info(f"🚀 Start 屎山代码 video {VID_NAME} at {log_file}")
                logger.info(f"Input folder: {INPUT_FOLDER}")
                logger.info(f"Crop dir: {CROP_DIR}")
                new_memory = json.load(open(f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/{mode}_memory_{VID_NAME}_{VERSION}.json"))

                missed_frames = []  # 临时记录这几帧路径，若之后又检测到就补回
                # memory = json.load(open(f"/data0/data/yhc/new_folder/selfmodify/ar_mem/ar_res_{VID_NAME}.json"))
                memory = usr(f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/{mode}_memory_{VID_NAME}_{VERSION}.json", unknown_list)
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
                    # 1️⃣ 检测当前帧memory准确性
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
                            # 2️⃣ 向后回溯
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
                                            logger.info(f"更新 {prev_path} action")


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
                                                model_path="/data0/data/yhc/new_folder/methods/RAFT/yolov10l.pt",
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
                                        logger.info("可能不在跑步，检查其他姿势")
                                        run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                        # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                        detect_flag,prev_evidence,best_score = check_dino_result(frame_evidence_dir, frame_name, check_type='posture',prev_evidence=prev_evidence)
                                if detect_flag:
                                    # === 保存回溯帧信息 ===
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

                            # 向前滚      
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
                                            logger.info(f"更新 {prev_path} action")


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
                                                model_path="/data0/data/yhc/new_folder/methods/RAFT/yolov10l.pt",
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
                                        logger.info("可能不在跑步，检查其他姿势")
                                        run_grounding(prev_path, frame_name=frame_name, qs=f'People', appearance=appearance)
                                        # logger.info(f"[Rollback DEBUG] frame_name {frame_name}")
                                        detect_flag, _ ,_= check_dino_result(frame_evidence_dir, frame_name, check_type='posture')
                                retrived.add(prev_path)
                                if detect_flag:
                                    # === 保存回溯帧信息 ===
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
            logger.info(f"程序结束运行，总耗时：{duration:.2f} 秒")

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
            print(f"🛑 检测到人为中断 KeyboardInterrupt！视频 {VID_NAME} 未继续执行。") 
            original_mem = f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"
            if os.path.exists(original_mem):
                os.remove(original_mem)
                print(f"🗑️ 已删除：{original_mem}")
            else:
                print(f"No {original_mem}")

            raise ValueError
        except Exception as e:
            print(f"⚠️ {VID_NAME}计算失败！详细错误如下：")
            traceback.print_exc()  # ✅ 打印完整堆栈（包括文件、行号）
            # 获取完整错误堆栈
            original_mem = f"/data0/data/yhc/new_folder/selfmodify/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"

            error_message = traceback.format_exc()
            # 发邮件通知
            # send_email(f"程序运行{VID_NAME}时出错啦！\n\n错误详情如下：\n{error_message}")
            time.sleep(30)


