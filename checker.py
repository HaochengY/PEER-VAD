import json
import glob
from logger import get_logger
import os
from qwen_api import *
from ultralytics import YOLO
from utils import save_bbox_crop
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
    pic_path = save_json_path.replace("similarity_cache.json", "similarity")
    pic_path = f"{pic_path}/{save_name}"
    if save_name in cache:
        similarity = cache[save_name]['similarity']
        logger.info(f"[compare faces] 直接读取 {pic_path} 得到相似度{similarity}")
        # logger.debug(f"[compare faces]{os.path.basename(img1_path)} vs {os.path.basename(img2_path)} → confidence={similarity:.3f}")
        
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

def check_cart(model, tokenizer, processor, img_path, VID_NAME, STATS, score):
    """
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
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
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    logger = get_logger(VID_NAME)
    if prev_evidence:
        similarity = compare_two_faces(VID_NAME, STATS, model, tokenizer, processor, img_path, prev_evidence)
        if similarity < 0.6:
            logger.info(f"[check_skateboard]低相似度")
            return 0, 0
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
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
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
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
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
    对 crop 图片运行 VQA 检测是否为滑板人
    只要回答里包含 'yes' 或 'true'（大小写不敏感）就返回 True
    """
    logger = get_logger(VID_NAME)
    qs_list = ['skateboarding']
    if prev_evidence:
        similarity = compare_two_faces(VID_NAME, STATS, model, tokenizer, processor, img_path, prev_evidence)
        if similarity < 0.6:
            logger.info(f"[check_skateboard]低相似度")
            return 0, 0
    if score is not None:
        return score, score
    else:
        logger.info("没有读取到json的分数，执行llm")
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
    if os.path.exists(anomaly_cache_path):
        with open(anomaly_cache_path, "r") as f:
            cache = json.load(f)
    else:
        cache = {}
    
    for evidence_path in evidence_list:
        try:
            score = cache[evidence_path][check_type]
            logger.info(f"直接从{anomaly_cache_path}中读取到{evidence_path}的{check_type}异常分为{score}")
            cache_exist = True
        except:
            score = None
            logger.info(f"{anomaly_cache_path}中不存在{evidence_path}的{check_type}异常分")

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
                    sort_keys=True  # ✅ 按键排序
                )
            logger.info(f"{evidence_path}的{check_type}异常分为{score}储存到 {anomaly_cache_path}")

        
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
    # final_dir = frame_evidence_dir.replace("anomaly", "result")
    # os.makedirs(final_dir, exist_ok=True)   # ⭐ 自动创建目录
    # final_path = os.path.join(final_dir, f"{img_name}.jpg")
    # shutil.copy2(best_path, final_path)
    # logger.info(f"[check_{check_type}] ✅ Found, and saved best evidence as {final_path}")
    # 删除其余（包括低分和其他高分但非最佳的）
    # for p in evidence_list:
    #     if p != best_path and os.path.exists(p):
    #         os.remove(p)
            # logger.info(f"[check_{check_type}] 🗑️ Deleted non-best evidence: {p}")
    return True, best_path, best_score




def check_speed(vid_name, CROP_DIR, frame_name, label):
    logger = get_logger(vid_name)

    key_name = f"{vid_name}_{frame_name}.jpg"
    speed_dict = json.load(open("/data0/data/yhc/new_folder/selfmodify/yhc_test.json"))
    # 帧里所有物体最大的速度
    speed = speed_dict[key_name][label]["zscore"]
    bbox = speed_dict[key_name][label]["bbox"]

    if bbox is not None:
        logger.info(f"[check_speed] Speed of {label} in {key_name} is {speed}")
                # 保存路径
        save_dir = f"{CROP_DIR}/anomaly"
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{frame_name}.jpg")
        real_img_path = f"/data1/yhc/dataset/shanghaitech/testing/frames/{vid_name}/{frame_name}.jpg"
        if speed >= 0.8:
            save_bbox_crop(real_img_path, bbox, label=label, save_path=save_path)
            logger.info(f"检测到异常速度，光流裁剪图已保存至：{save_path}")
            return speed, save_path

        else:
            logger.info(f"未检测到异常速度光")
            return speed, None


    else:
        logger.info(f"[check_speed] {label} dosen't exist in {key_name}")
    return None, None


    # elif action in ['skateboard']:
    #     speed_dict = json.load(open("/data0/data/yhc/new_folder/selfmodify/all_z_speed_2.json"))
    #     return max(speed_dict[key_name]['motorcycle'], 0)
    




def check_obj_confidence_yolo(image_path, obj, VID_NAME, CROP_DIR, 
                              model_path="/data0/data/yhc/models/yolov8n.pt", 
                              device="cuda"):
    logger = get_logger(VID_NAME)

    # 允许的类别
    if obj in ["car", "cart", "motorcycle"]:
        obj_list = ["car", "truck", "bus", "motorcycle"]
    elif obj == "bicycle":
        obj_list = ["bicycle"]
    elif obj == "skateboard":
        obj_list = ["skateboard", "motorcycle"]
    else:
        raise TypeError("非允许的类")
    # 加载 YOLO
    model = YOLO(model_path)
    model.to(device)

    # 推理
    results = model(image_path, verbose=False)
    if len(results) == 0 or len(results[0].boxes) == 0:
        return 0.0, None

    r = results[0]
    boxes = r.boxes
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    names = r.names  # 类别名映射

    # 检查 YOLO 是否包含所需类别
    for name in obj_list:
        if name not in names.values():
            raise ValueError(f"❌ 目标 '{name}' 不在模型类别中。当前模型可检测: {list(names.values())[:20]}")

    # 收集所有目标类别对应的置信度 + box
    candidate_boxes = []
    for name in obj_list:
        obj_id = [k for k, v in names.items() if v == name][0]

        for conf, cid, box in zip(confs, cls_ids, boxes.xyxy):
            if cid == obj_id:
                candidate_boxes.append((float(conf), box.cpu().numpy(), name))

    if candidate_boxes:
        # ================================
        # ⭐ 选择置信度最高的检测结果
        # ================================
        best_conf, best_box, best_name = max(candidate_boxes, key=lambda x: x[0])
        best_conf = round(best_conf, 4)

        logger.info(f"[check_obj_confidence_yolo] {image_path} → best {best_name}, conf={best_conf}")

        # ================================
        # ⭐ 裁剪最高置信度的小块
        # ================================
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        x1, y1, x2, y2 = map(int, best_box)
        crop = img.crop((x1, y1, x2, y2))

        # 保存路径
        if CROP_DIR:
            save_dir = f"{CROP_DIR}/anomaly"
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, os.path.basename(image_path))

            crop.save(save_path)

            logger.info(f"[check_obj_confidence_yolo] 🖼️ 已保存裁剪图像到: {save_path}")

            return best_conf, save_path
        return best_conf, best_name

    # 若未检测到任何目标，打印检测到的类别及其置信度
    logger.info(f"[YOLO]⚠️ 未检测到目标 {obj_list} in {image_path}")
    detected = {}
    for cid, conf in zip(cls_ids, confs):
        cname = names.get(cid, f"id_{cid}")
        detected.setdefault(cname, []).append(float(conf))
    msg = "🔍 检测到的类别如下：\n"
    for cname, conf_list in sorted(detected.items(), key=lambda x: -max(x[1])):
        msg += f"   {cname:<15} → max_conf = {max(conf_list):.4f}, count = {len(conf_list)}\n"
    logger.info(msg.strip())
    if CROP_DIR:
        return 0.0, None  
    else:
        return 0.0, None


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


def verify_anchor(VID_NAME, CROP_DIR, STATS, model, tokenizer, processor, current_path, action):
    logger = get_logger(VID_NAME)
    s_action = False
    s_obj = False
    s_opt = False
    yolo_result = -1.0
    prev_evidence = None
    if action in ["bicycle", "car"]:
        yolo_result, _ = check_obj_confidence_yolo(
            image_path=current_path,
            obj=action,
            VID_NAME=VID_NAME, 
            CROP_DIR=CROP_DIR,
            model_path="/data0/data/yhc/new_folder/methods/RAFT/yolov10l.pt",
            device="cuda"
        )
        s_obj = (yolo_result is not None) and (yolo_result >= 0.3)
        frame_name = current_path.split(".")[0][-3:]
        frame_evidence_dir = os.path.join(CROP_DIR, 'anomaly')

        # 自行车：YOLO 没检到，再用 Dino 尝试一次
        if action == "bicycle" and not s_obj:
            run_grounding(current_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance='anomaly')
            s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
                frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="bicycle", prev_evidence=prev_evidence
            )

        # 车辆：静止车不当异常
        if action == "car":
            is_stable = check_car_speed(VID_NAME, current_path)
            if is_stable:
                # 静止车直接认为不异常
                s_obj = False
                s_opt = False
        detect_flag = bool(s_action or s_obj or s_opt)
        if detect_flag:
            logger.info(f"{current_path}没问题")
        else:
            logger.info(f"{current_path}有问题，跳过")

        return detect_flag
    else:
        return True