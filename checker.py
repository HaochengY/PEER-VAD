import json
import glob
from logger import get_logger
import os
from qwen_api import *
from ultralytics import YOLO

def compare_two_faces(VID_NAME, STATA, model, tokenizer, processor, img1_path, img2_path,
                      lang="en", resize_to=(512, 512)):
    """
    将两张图片统一 resize 到固定大小后拼接，调用大模型判断是否为同一人。

    Args:
        resize_to (tuple[int,int]): 统一尺寸，如 (512,512)
    """
    # --- 读取图片并统一尺寸 ---
    logger = get_logger(VID_NAME)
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
            STATS=STATA,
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

def check_cart(model, tokenizer, processor, img_path, VID_NAME, STATS, prev_evidence):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    logger = get_logger(VID_NAME)
    confidence = 0.0
    similarity = 1
    for post in ['walking with a trolley or cart']:
        question = f"Is the person in this image {post}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
        confidence = float(result['Yes'])

        logger.info(f"[check_cart] Confidence of abnormalin {img_path} is {confidence}(with similarity {similarity})")

        # logger.info(f"[check_{post}] Confidence of finding runner in {img_path} is {confidence}")
        if confidence > 0.6:
            return confidence, post
    return confidence, None


def check_posture(model, tokenizer, processor, img_path, VID_NAME, STATS, prev_evidence):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    logger = get_logger(VID_NAME)

    for post in ['fighting', 'jumping', 'kicking']:
        question = f"Is the person in this image {post}?"
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
        confidence = float(result['Yes'])
        similarity = -1
        if prev_evidence:
            similarity = compare_two_faces(VID_NAME, STATS, model, tokenizer, processor, img_path, prev_evidence)
            if similarity < 0.6:
                logger.info(f"[check_{post}]如果不考虑相似度，他的得分是{confidence}")
        logger.info(f"[check_{post}] Confidence of abnormal is {confidence}(with similarity {similarity})")

        # logger.info(f"[check_{post}] Confidence of finding runner in {img_path} is {confidence}")
        if confidence > 0.6:
            return confidence, confidence, post
    return 0, confidence, None

def check_bicycle(model, tokenizer, processor, img_path, VID_NAME, STATS):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    logger = get_logger(VID_NAME)
    question = "Is the person in this image riding a bicycle?"
    result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
    confidence = float(result['Yes'])
    logger.info(f"[check_bicycle] Confidence of finding bicycle in {img_path} is {confidence}")
    return confidence


def check_skateboard(model, tokenizer, processor, img_path, VID_NAME, STATS, prev_evidence):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    logger = get_logger(VID_NAME)
    qs_list = ['skateboarding', 'riding a motorcycle']
    qs_list = ['skateboarding']

    for qs in qs_list:
        question = f'''Is the person in this image {qs}?Check strictly for the physical presence of a skateboard on the ground.
        A skateboard = a separate wooden (or plastic) board with **four wheels**.
        Shoes, feet, shadows, pants, or unusual walking posture are NOT skateboards.
        '''
        result = yes_no_probability_and_answer(model, tokenizer, processor, img_path, question, STATS, lang="en")
        confidence = float(result['Yes'])
        similarity = -1
        if prev_evidence:
            similarity = compare_two_faces(VID_NAME, STATS, model, tokenizer, processor, img_path, prev_evidence)
            if similarity < 0.6:
                logger.info(f"[check_skateboard]如果不考虑相似度，他的得分是{confidence}")
        # cache_path = img_path.replace("anomaly", "cache/person")
        logger.info(f"[check_skateboard] Confidence of finding {qs} is {confidence}(with similarity {similarity})")
        if confidence > 0.7:
            return confidence, confidence
    return 0, confidence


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
                score, org_score = check_skateboard(model, tokenizer, processor, evidence_path, VID_NAME, STATS, prev_evidence)
                
            elif check_type == "bicycle":
                ts = 0.7
                score = check_bicycle(model, tokenizer, processor, evidence_path, VID_NAME, STATS)
            elif check_type == "posture":
                ts=0.6
                score, org_score, flag = check_posture(model, tokenizer, processor, evidence_path, VID_NAME, STATS, prev_evidence)
            elif check_type == "cart":
                ts=0.6
                score, flag = check_cart(model, tokenizer, processor, evidence_path, VID_NAME, STATS, prev_evidence)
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




def check_speed(vid_name, frame_name, action):
    logger = get_logger(vid_name)

    key_name = f"{vid_name}_{frame_name}.jpg"
    if action in ["running", "jumping", "fighting"]:
        speed_dict = json.load(open("/data0/data/yhc/new_folder/selfmodify/raft_zscore_speed_smoothed.json"))
        # 帧里所有物体最大的速度
        speed = speed_dict.get(key_name, 0.0)
        logger.info(f"[check_speed] Speed for {key_name} is {speed}")
        return speed 

    elif action in ['skateboard']:
        speed_dict = json.load(open("/data0/data/yhc/new_folder/selfmodify/all_z_speed_2.json"))
        return max(speed_dict[key_name]['motorcycle'], 0)
    




def check_obj_confidence_yolo(image_path, obj, VID_NAME, CROP_DIR, model_path="/data0/data/yhc/models/yolov8n.pt", device="cuda"):
    logger = get_logger(VID_NAME)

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


def check_car_speed(VID_NAME, image_path):
    logger = get_logger(VID_NAME)

    speed_dict_org = json.load(open("/data0/data/yhc/new_folder/selfmodify/all_z_speed_2.json"))
    key = f"{image_path[-15:-8]}_{image_path[-7:-4]}.jpg"
    car_speed = max(speed_dict_org[key]['car'], speed_dict_org[key]['motorcycle'], speed_dict_org[key]['bicycle'], speed_dict_org[key]['truck'])
    if car_speed < 0.15:
        logger.info(f"[checking_car_speed] 图中车的速度是{car_speed}，小于0.5，是静止车辆")
        return True
    else:
        logger.info(f"[checking_car_speed] 图中车的速度是{car_speed}，大于0.5，是移动的车辆")
        return False