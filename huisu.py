from utils import *
from groundingdino_api import *
from checker import *
import re
import itertools
from logger import get_logger
import traceback
import os
import re

def get_last_evidence(video_id, frame_name, action):
    """
    在指定 GroundingDINO result 目录下，查找所有以 action 开头的文件夹，
    从其内部收集所有帧编号，返回与 frame_name 最近的那一帧的完整路径。
    """

    root = f"/data1/yhc/dataset/shanghaitech/selfmodify/crop/{video_id}/result"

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

    return fpath_best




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
        

def normalize_action(action: str, image_path: str, VID_NAME: str):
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
        # yolo_result, yolo_cate = check_obj_confidence_yolo(
        #     image_path=image_path,
        #     obj=action,
        #     VID_NAME=VID_NAME, 
        #     CROP_DIR=None,
        #     model_path="/data0/data/yhc/new_folder/methods/RAFT/yolov10l.pt",
        #     device="cuda"
        # )
        # s_obj = (yolo_result is not None) and (yolo_result >= 0.2)
        # if not s_obj:
        #     if action == 'cart':
        #         return action
        #     else:
        #         return None
        # else:
        #     return yolo_cate
    # 🏃‍♂️ 跑步类
    if action in ("running", "jogging", "run", "lying", "jumping"):
        return "running"
    # ❓ 未知
    if action == "unknown":
        return "unknown"

    # 如果不匹配任何规则
    return action



def upload_memory(new_memory, img_name, evidence_path, action, VID_NAME, VERSION, benchmark, save_p=None):
    """
    更新 memory：
    - 如果与上一个片段连续 → 合并后删除后段；
    - 否则 → 启动新的 action_n。
    """
    logger = get_logger(VID_NAME)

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
                last_frame_prev = float(new_memory[prev_key]["period"][-1][-7:-4])
                first_frame_curr = float(new_memory[action]["period"][0][-7:-4])

                
                if first_frame_curr <= last_frame_prev + 1:
                    logger.info(f"🔗 检测到连续: 合并 {prev_key} + {action}")
                    new_memory[prev_key]["period"].extend(new_memory[action]["period"])
                    new_memory[prev_key]["period"] = list(set(dict.fromkeys(new_memory[prev_key]["period"])))
                    new_memory[prev_key]["period"].sort(
                        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
                    )
                    del new_memory[action] 
                    key = prev_key
                    stop = True

    # 1118 保存证据：
    if evidence_path:
        evidence_dir = os.path.dirname(evidence_path)
        final_dir = evidence_dir.replace("cache", f"result/{key}")
        os.makedirs(final_dir, exist_ok=True)   # ⭐ 自动创建目录
        final_path = evidence_path.replace("cache", f"result/{key}")
        shutil.copy2(evidence_path, final_path)
        logger.info(f"储存证据到{final_path}")
    # 保存

    # ⭐⭐ 在事件级别加生成时间
    from datetime import datetime
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for evt_data in new_memory.values():
        evt_data["generated_time"] = current_time
    save_dir = f"/data0/data/yhc/new_folder/selfmodify/resource/result/{benchmark}/{VID_NAME}"
    os.makedirs(save_dir, exist_ok=True)
    if not save_p:
        save_path = os.path.join(save_dir, f"original_memory_{VID_NAME}_{VERSION}.json")
    else:
        save_path = os.path.join(save_dir, save_p)

    with open(save_path, "w") as f:
        json.dump(
            dict(sorted(new_memory.items(), key=sort_key_event)),
            f,
            indent=2
        )
    logger.info(f"Memory 保存成功: {os.path.basename(img_name)} 到 {save_path}")
    length = len(new_memory[key]["period"])
    tol = get_tol(length)
    return key, new_memory, stop, tol



def eval_frame_for_action(
    model, 
    tokenizer,
    processor,
    action,
    prev_path,
    frame_name,
    appearance,
    VID_NAME,
    CROP_DIR,
    STATS,
    prev_evidence
):
    """
    对单帧 prev_path 针对给定 action 做检测，返回：
        s_action: 小物体 / 姿态检测是否异常 (bool)
        s_obj   : YOLO 目标检测是否异常 (bool)
        s_opt   : 光流 / 速度检测是否异常 (bool)
        action_result : Dino / 小物体打分（数值）
        yolo_result   : YOLO 置信度（数值）
        optical_result: 光流 / 速度得分（数值或 None）
        prev_evidence: 更新后的 evidence（给 check_dino_result 用）
    """
    frame_evidence_dir = os.path.join(CROP_DIR, appearance)
    logger = get_logger(VID_NAME)

    s_action = False
    s_obj = False
    s_opt = False
    action_result = -1.0
    yolo_result = -1.0
    optical_result = None  # 不一定每类都用到

    # === 1) 滑板 ===
    if action == "skateboard":
        run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance=appearance)
        s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
            frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="skateboard", prev_evidence=prev_evidence
        )
    # === 2) 推车 ===
    elif action == "cart":
        s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
            frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="cart", prev_evidence=prev_evidence
        )
        if not action_result:
            # 初次没检到，再做一次 grounding
            run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="Cart", appearance=appearance)
            s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
                frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="cart", prev_evidence=prev_evidence
            )

    # === 3) 自行车 / 车 ===
    elif action in ["bicycle", "car", "motorcycle"]:
        yolo_result, prev_evidence = check_obj_confidence_yolo(
            image_path=prev_path,
            obj=action,
            VID_NAME=VID_NAME, 
            CROP_DIR=CROP_DIR,
            model_path="/data0/data/yhc/new_folder/methods/RAFT/yolov10l.pt",
            device="cuda"
        )
        s_obj = (yolo_result is not None) and (yolo_result >= 0.3)

        # 自行车：YOLO 没检到，再用 Dino 尝试一次
        logger.info("自行车：YOLO 没检到，再用 Dino 尝试一次")
        if action == "bicycle" and not s_obj:
            run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance=appearance)
            s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
                frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="bicycle", prev_evidence=prev_evidence
            )

        # 车辆：静止车不当异常
        if action in ["car", "bicycle"]:
            is_stable = check_car_speed(VID_NAME, prev_path, action)
            if is_stable:
                s_obj = False
                s_opt = False

    # === 4) 人体姿态类：跑 / 跳 / 打架 ===
    elif action in ["running", "jumping", "fighting"]:

        run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance=appearance)
        # 姿态整体看作一种异常类型
        s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
            frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="posture", prev_evidence=prev_evidence
        )
        label = 'person'
        if not s_action:
            optical_result, prev_evidence = check_speed(VID_NAME, CROP_DIR, frame_name, label)
            s_opt = optical_result >= 0.8 if optical_result else False
    # === 4) 人体姿态类：跑 / 跳 / 打架 ===
    elif action in ["segway"]:
        run_grounding(prev_path, VID_NAME, CROP_DIR, STATS, frame_name=frame_name, qs="People", appearance=appearance)
        # 姿态整体看作一种异常类型
        s_action, prev_evidence, action_result = check_dino_result(model, tokenizer, processor,
            frame_evidence_dir, frame_name, VID_NAME, STATS, check_type="segway", prev_evidence=prev_evidence
        )

    # 其他 action：暂时不做检测，保持 False
    else:
        pass

    return {
        "s_action": s_action,
        "action": action,
        "s_obj": s_obj,
        "s_opt": s_opt,
        "action_result": action_result,
        "yolo_result": yolo_result,
        "optical_result": optical_result,
        "prev_evidence": prev_evidence,
    }


def rollback_for_action(
    mode,
    model,
    tokenizer,
    processor,
    direction,
    action,
    cur_action,          # 写入 memory 时用的最终标签（你原来用的是 cur_action）
    appearance,
    img_path,
    VID_NAME,
    VERSION,
    CROP_DIR,
    STATS,
    benchmark,
    memory,
    new_memory,
    start_frame,
    end_frame,
    prev_evidence,
    max_fail_streak,
    rollback_frames=200,
):
    """
    从当前 img_path 向前回溯，尝试寻找该 action 的更早证据。
    成功时会：
        - 恢复 missed_frames
        - 更新 new_memory / memory
    返回：
        stop_flag: 是否需要上层逻辑提前停止
        prev_evidence: 更新后的 evidence
        max_fail_streak: 可能在 upload_memory 中被更新，返回给调用方
    """
    logger = get_logger(VID_NAME)
    current_path = img_path
    missed_frames = []
    fail_count = 0
    stop_flag = False

    for step in range(rollback_frames):
        if direction == 'backward':
            if mode == 'usr' and start_frame:
                if start_frame == current_path:
                    break
            if step == 0:
                prev_path = current_path
            else:
                prev_path = find_last_frame(current_path)
            symbol = "↩️ 回溯上一帧 "
        elif direction == 'forward':
            if mode == 'usr' and end_frame:
                if end_frame == current_path:
                    break
            if step == 0:
                prev_path = current_path
            else:
                prev_path = find_next_frame(current_path)
            symbol = "↩️ 回溯下一帧"


        if not prev_path:
            logger.warning("No previous frame found, stopping rollback.")
            stop_flag=True
            break
        if step > 0:
            if is_frame_revised_by_prefix(cur_action, prev_path, new_memory):
                logger.info(f"{prev_path} has already been revised by another {action.split('_')[0]} event, skip.")
                break

        # === 如果这帧已经在 memory 里并且已经标过这个 action ===
        if prev_path in memory:
            # ===== 1118 改动 遇见memory的不连上了=====
            # prev_action_list = memory[prev_path].get("action", [])
            # if action in prev_action_list:
            #     logger.info(f"🛑 Frame {prev_path} already has action {action} in memory, end rollback here.")
            #     # 把之前miss掉的帧补回
            #     if missed_frames:
            #         logger.info(f"🔄 Found {action} again — recovering {len(missed_frames)} missed frames.")
            #         for missed_path in missed_frames:
            #             pass
            #             # upload_memory(new_memory, missed_path, appearance, cur_action, VID_NAME, VERSION)
            #         missed_frames.clear()
            #     # 不要求 stop 上层，只是本次 rollback 到头了
            #     return False, prev_evidence, max_fail_streak

            # else:
            #     # 这帧有 memory 但没这个 action，可以追加
            #     prev_action_list.append(action)
            #     logger.info(f"更新 {prev_path} action: {prev_action_list}")
            # ===== 1118改动end========
            pass
        logger.info(f"{symbol} step {step+1}: {prev_path}")

        frame_name = prev_path.split(".")[0][-3:]
        # === 1125
        if new_memory and not prev_evidence:
            prev_evidence = get_last_evidence(VID_NAME, frame_name, action) 
            logger.info(f"更新 行为{action} prev_evidence 为 {prev_evidence} 以便下次检测使用")
        # === 对本帧做检测 ===
        eval_result = eval_frame_for_action(
            model=model, 
            tokenizer=tokenizer,
            processor=processor,
            action=action,
            prev_path=prev_path,
            frame_name=frame_name,
            appearance=appearance,
            VID_NAME=VID_NAME,
            CROP_DIR=CROP_DIR,
            STATS = STATS,
            prev_evidence=prev_evidence,
        )
        # 拿回更新后的 evidence
        prev_evidence = eval_result["prev_evidence"]

        s_action = eval_result["s_action"]
        action = eval_result["action"]
        s_obj = eval_result["s_obj"]
        s_opt = eval_result["s_opt"]
        action_result = eval_result["action_result"]
        yolo_result = eval_result["yolo_result"]
        optical_result = eval_result["optical_result"] 
        optical_result = float(f"{optical_result:.4f}") if optical_result is not None else None

        # === 最终是否算“检测到异常” ===
        detect_flag = bool(s_action or s_obj or s_opt)
        detect_emoji = "🏆" if detect_flag else "❌"
        if frame_name == '233':
            pass
        logger.info(f"========== frame {frame_name} ===========")
        logger.info(f" 证据路径: {prev_evidence}")
        logger.info(f" 小物体得分: {action_result}, 是否异常: {s_action}")
        logger.info(f" YOLO得分: {yolo_result}, 是否异常: {s_obj}")
        logger.info(f" 光流得分: {optical_result}, 是否异常: {s_opt}")
        logger.info(f" 综合是否异常: {detect_emoji} {detect_flag}")
        if detect_flag:
            logger.info(f" 异常类型: {action}")

        logger.info("=================================")

        if detect_flag:
            # 先把这一路上 miss 掉的帧补回
            if missed_frames:
                logger.info(f"🔄 Found {action} again — recovering {len(missed_frames)} missed frames.")
                # 1118改动start missin的因为没证据，所以不加回来=====
                # for missed_path in missed_frames:
                #     upload_memory(new_memory, missed_path, appearance, cur_action, VID_NAME, VERSION)
                # # 1118 改动end ======
                missed_frames.clear()
            # 然后把当前这一帧写进 memory
            _, new_memory, stop_flag, max_fail_streak = upload_memory(
                new_memory, prev_path, prev_evidence, cur_action, VID_NAME, VERSION, benchmark
            )
            # if stop_flag:
            #     # 上层可以通过 stop_flag 决定是否整体提前退出
            #     return True, prev_evidence, max_fail_streak, new_memory

            # 成功检测到，重置 fail 计数，继续往前再滚
            current_path = prev_path
            fail_count = 0
            continue

        # === 没检测到，fail+1，加入 missed_frames ===
        fail_count += 1
        missed_frames.append(prev_path)
        logger.info(f"⚠️ No {action} in {prev_path} (fail streak {fail_count}/{max_fail_streak})")
        current_path = prev_path

        if fail_count >= max_fail_streak:
            logger.info(f"🛑 Consecutively failed {max_fail_streak} times. Stopping rollback.")
            break

    return stop_flag, prev_evidence, max_fail_streak, new_memory




def clean_memory(VID_NAME, memory_path, mode='max'):
    logger = get_logger(VID_NAME)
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



def usr(VID_NAME, memory_path):
    logger = get_logger(VID_NAME)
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


