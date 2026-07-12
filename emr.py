import os
import re
import json
import numpy as np
from PIL import Image
import torch
import clip
import matplotlib.pyplot as plt
from logger import get_logger


# ==============================================================
# 1. 工具函数：解析帧编号
# ==============================================================
def get_frame_num_from_filename(name):
    """从 xxx.jpg 或 xxx_2.jpg 中提取前面的数字帧号"""
    name = os.path.splitext(os.path.basename(name))[0]
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else None


# ==============================================================
# 2. 在 key 文件夹中收集 start~end 区间的所有 evidence
# ==============================================================
def collect_evidence_images(folder, start_frame, end_frame):
    if not os.path.exists(folder):
        return []

    imgs = []
    for f in os.listdir(folder):
        if f.lower().endswith(".jpg"):
            n = get_frame_num_from_filename(f)
            if n is not None and start_frame <= n <= end_frame:
                imgs.append(os.path.join(folder, f))
    return sorted(imgs)


# ==============================================================
# 3. period → 起止帧
# ==============================================================
def get_period_range(period_list):
    nums = [
        int(os.path.splitext(os.path.basename(p))[0]) for p in period_list
    ]
    return min(nums), max(nums)


# ==============================================================
# 4. 收集整个内存里的 evidence
# ==============================================================
def collect_all_res_evidence(res, base_folder):
    evidence_map = {}

    for key, v in res.items():
        period = v.get("period", [])
        if not period:
            continue

        start_f, end_f = get_period_range(period)
        folder = os.path.join(base_folder, key)

        evidence_map[key] = collect_evidence_images(folder, start_f, end_f)

    return evidence_map


# ==============================================================
# 5. 加载 CLIP
# ==============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess = clip.load("ViT-B/32", device=device)


def extract_clip_feat(img_path):
    try:
        img = Image.open(img_path).convert("RGB")
        img = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = clip_model.encode_image(img)
        return feat.cpu().numpy()[0]
    except:
        return None


# ==============================================================
# 6. 为每个事件计算平均 CLIP 特征
# ==============================================================
def compute_avg_clip_features(evidence_map):
    feat_dict = {}

    for key, imgs in evidence_map.items():
        feats = []
        for p in imgs:
            f = extract_clip_feat(p)
            if f is not None:
                feats.append(f)
        if feats:
            feat_dict[key] = np.mean(np.stack(feats), axis=0)

    return feat_dict


# ==============================================================
# 7. 计算视觉相似度矩阵
# ==============================================================
def compute_similarity_matrix(feat_dict):
    keys = list(feat_dict.keys())
    N = len(keys)
    sim_m = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            f1, f2 = feat_dict[keys[i]], feat_dict[keys[j]]
            sim = np.dot(f1, f2) / (np.linalg.norm(f1)*np.linalg.norm(f2)+1e-8)
            sim_m[i, j] = sim

    return keys, sim_m


# ==============================================================
# 8. center frame
# ==============================================================
def get_center_frame(period):
    nums = sorted([
        int(os.path.splitext(os.path.basename(p))[0]) for p in period
    ])
    return nums[len(nums)//2]


# ==============================================================
# 9. event length
# ==============================================================
def get_event_length(period):
    nums = sorted([
        int(os.path.splitext(os.path.basename(p))[0]) for p in period
    ])
    return nums[-1] - nums[0] + 1


# ==============================================================
# 10. 视觉 × 衰减 × 长度提升
# ==============================================================
def fuse_similarity(sim_matrix, keys, period_map, sigma=50):
    """
    sim_matrix: CLIP 视觉相似度矩阵 (NxN)
    keys: key 顺序，与 sim_matrix 对应
    period_map: {key: period_list} 其中 period_list 是 raw memory 的 period
    sigma: 控制时间衰减的强度

    返回:
        sim_new: 时间-视觉融合后的矩阵
        decay: 边界衰减矩阵
    """

    # =====================================================
    # 1. 解析每个事件的起始帧和结束帧
    # =====================================================
    info = {}
    for k in keys:
        nums = sorted([
            int(os.path.splitext(os.path.basename(p))[0])
            for p in period_map[k]['period']
        ])
        s, e = nums[0], nums[-1]
        info[k] = (s, e)   # (start, end)
    
    N = len(keys)
    decay = np.zeros((N, N))
    sim_new = np.zeros((N, N))

    # =====================================================
    # 2. 计算 boundary distance 衰减
    # =====================================================
    # 计算边界曼哈顿距离
    for i in range(N):
        s1, e1 = info[keys[i]]
        for j in range(N):
            s2, e2 = info[keys[j]]

            # 段之间的最小距离（不重叠→正距离；重叠/相连→0）
            if e1 < s2:
                d = s2 - e1
            elif e2 < s1:
                d = s1 - e2
            else:
                d = 0

            # 惩罚函数：不提升，只惩罚远距离
            decay[i, j] = np.exp(-(d ** 2) / (2 * sigma ** 2))

    sim_new = sim_matrix * decay
    return sim_new, decay

import json
import os

def build_json_outputs(events, single_periods, global_period, vid_name):
    """
    输入：
        events          —— 事件名列表，例如 ['skateboard_10', 'skateboard_11', ...]
        single_periods  —— 每个事件自己的帧列表
        global_period   —— (全局开始帧, 全局结束帧)
        vid_name        —— '01_0015'

    输出：
        json_all  —— 每个事件独立输出
        json_real —— 全局异常跨度
    """

    # 用于路径前缀
    frame_base = f"/data1/yhc/dataset/shanghaitech/testing/frames/{vid_name}"

    # =====================================================
    # 1. json_all（每个事件独立的 period）
    # =====================================================
    json_all = {}

    for evt in events:
        frames = single_periods[evt]
        json_all[evt] = {
            "period": [
                f"{frame_base}/{f:03d}.jpg"  # 3 位数补零
                for f in frames
            ]
        }

    # =====================================================
    # 2. json_real（一个合并后的大 period）
    # =====================================================
    start_f, end_f = global_period

    # json_real = {
    #     prefix(event): {     # 你可以改成 prefix(event)
    #         "period": [
    #             f"{frame_base}/{f:03d}.jpg"
    #             for f in range(start_f, end_f + 1)
    #         ]
    #     }
    # }
    json_real = None
    return json_all, json_real



def summarize_events(events, res):
    """
    输入：events ＝ ["skateboard_10", "skateboard_11", ...]
    输出：events, single_periods, global_period
    """
    single_periods = {}
    all_frames = []

    for key in events:
        frame_list = []
        for path in res[key]["period"]:
            f = int(os.path.splitext(os.path.basename(path))[0])
            frame_list.append(f)

        frame_list = sorted(frame_list)
        single_periods[key] = frame_list
        all_frames.extend(frame_list)

    global_period = (min(all_frames), max(all_frames))

    return events, single_periods, global_period

import numpy as np

def merge_events_strict(vid_name, keys, sim_new, threshold, safeguard=0.8, group_by_prefix=True):
    """
    输入：
        threshold : 主阈值，决定两个事件是否有资格成为“朋友”
        safeguard : 兜底阈值（保障值）。
                    防止 A-B-C 链式误连。
                    当试图合并簇 X 和簇 Y 时，会检查 X 和 Y 中所有节点对的相似度。
                    只有当【最差】的一对相似度也 > safeguard 时，才允许合并。
                    建议设为比 threshold 低一些的值（例如 threshold=0.75, safeguard=0.5）。
    """
    
    # 假设你有一个 get_logger 函数
    # logger = get_logger(vid_name) 
    # 这里为了演示方便用 print 代替，请自行替换回 logger
    def log(msg):
        print(msg)

    log("================= 🔍 原始事件列表 =================")
    log(keys)

    # 1. 分组逻辑（保持不变）
    if group_by_prefix:
        groups = {}
        for k in keys:
            pref = k.split("_")[0]
            groups.setdefault(pref, []).append(k)
    else:
        groups = {"ALL": list(keys)}

    clusters_all = []

    # 2. 处理每个分组
    for pref, evts in groups.items():
        log(f"\n================= 🔧 处理组：{pref} =================")
        
        n_evts = len(evts)
        if n_evts == 0:
            continue
        if n_evts == 1:
            clusters_all.append(evts)
            continue

        # 建立 key 到 全局 index 的映射，方便查 sim_new 矩阵
        key_to_global_idx = {k: keys.index(k) for k in evts}
        
        # --- 核心修改：不再构建无向图直接DFS，而是提取边并排序 ---
        
        # 2.1 收集所有潜在的边 (sim >= threshold)
        edges = []
        for i in range(n_evts):
            for j in range(i + 1, n_evts):
                k1, k2 = evts[i], evts[j]
                idx1, idx2 = key_to_global_idx[k1], key_to_global_idx[k2]
                sim = sim_new[idx1, idx2]
                
                if sim >= threshold:
                    edges.append({
                        'k1': k1, 'k2': k2, 
                        'idx1': idx1, 'idx2': idx2,
                        'sim': sim
                    })
        
        # 2.2 按相似度从高到低排序 (贪心策略：先合并最像的)
        edges.sort(key=lambda x: x['sim'], reverse=True)
        log(f"  筛选出 {len(edges)} 条候选边 (sim >= {threshold})，已按降序排列")

        # 2.3 初始化簇：开始时每个人都是一个独立的簇
        # 结构：clusters_map = { 'event_key': set(['event_key', ...]) }
        # 每个 key 指向它所属的那个集合对象
        current_clusters = {} 
        for k in evts:
            current_clusters[k] = {k} # 初始集合只包含自己

        # 2.4 遍历边，尝试合并
        for edge in edges:
            k1, k2 = edge['k1'], edge['k2']
            
            set1 = current_clusters[k1]
            set2 = current_clusters[k2]

            # 如果已经是同一个簇，跳过
            if set1 is set2:
                continue

            # === 🛡️ 兜底保障机制 (Safeguard) ===
            # 在合并 set1 和 set2 之前，检查它们是否“真的”可以融合
            # 策略：Complete Linkage (全链接) 的变体
            # 检查 set1 中的每个元素与 set2 中的每个元素的相似度
            # 只要有一对相似度低于 safeguard，就拒绝合并（或者是计算平均值）
            
            can_merge = True
            min_pair_sim = 1.0
            
            for m1 in set1:
                for m2 in set2:
                    # 查全局矩阵
                    i1 = key_to_global_idx[m1]
                    i2 = key_to_global_idx[m2]
                    s = sim_new[i1, i2]
                    
                    if s < min_pair_sim:
                        min_pair_sim = s
                    
                    # 如果发现任何一对极其不像，直接因“这门亲事我反对”而终止
                    if s < safeguard:
                        can_merge = False
                        log(f"    🚫 拒绝合并 [{k1}...] 和 [{k2}...]，因为 {m1} 和 {m2} 相似度只有 {s:.4f} (< {safeguard})")
                        break
                if not can_merge:
                    break
            
            if can_merge:
                # 执行合并
                log(f"    ✔ 合并: {list(set1)} + {list(set2)} (边: {k1}-{k2}={edge['sim']:.4f}, 最差互连={min_pair_sim:.4f})")
                
                # 将 set2 的元素全部加到 set1
                set1.update(set2)
                
                # 更新指针：让 set2 中所有元素的指针都指向 set1
                for node in set2:
                    current_clusters[node] = set1
            else:
                # 虽然 k1 和 k2 很像，但它们的家族如果不合，就不合并
                pass

        # 2.5 提取最终结果 (去重)
        unique_sets = []
        seen_ids = set()
        for k in evts:
            cluster_obj = current_clusters[k]
            if id(cluster_obj) not in seen_ids:
                unique_sets.append(sorted(list(cluster_obj)))
                seen_ids.add(id(cluster_obj))
        
        clusters_all.extend(unique_sets)
        for c in unique_sets:
            log(f"  → 得到 Cluster: {c}")

    log("\n================= 🎉 最终事件簇 =================")
    log(clusters_all)

    return clusters_all

import os
from collections import defaultdict

def build_merged_event_json(clusters, res):
    """
    根据 clusters（事件簇）构建新的合并结果 JSON。

    新规则：
        majority_class = cluster 内，每类 period 总长度之和最大的那个类

    参数:
        clusters: List[List[str]]
        res: 原 memory json，每个事件包含 { "period": [...] }
    """

    merged_json = {}
    merged_id = 1

    for cluster in clusters:

        # ======================================
        # 1️⃣ 统计每个 prefix 的 period 总帧数
        # ======================================
        duration_sum = defaultdict(int)

        for event in cluster:
            prefix = event.split("_")[0]
            period_list = res[event]["period"]
            duration_sum[prefix] += len(period_list)

        # 找 period 最长的类别作为 majority class
        majority_class = max(duration_sum.items(), key=lambda x: x[1])[0]

        # ======================================
        # 2️⃣ 收集该 cluster 的所有帧
        # ======================================
        all_frames = []
        for event in cluster:
            for p in res[event]["period"]:
                fnum = int(os.path.splitext(os.path.basename(p))[0])
                all_frames.append(fnum)

        if not all_frames:
            continue

        s, e = min(all_frames), max(all_frames)
        merged_frames = list(range(s, e + 1))

        # ======================================
        # 3️⃣ 构造 merged period 路径
        # ======================================
        sample_path = res[cluster[0]]["period"][0]
        prefix_dir = os.path.dirname(sample_path)

        merged_paths = [
            os.path.join(prefix_dir, f"{str(i).zfill(3)}.jpg")
            for i in merged_frames
        ]

        # ======================================
        # 4️⃣ 写入新的 JSON
        # ======================================
        new_key = f"{majority_class}_merged_{merged_id}"

        merged_json[new_key] = {
            "period": merged_paths,
            "source_events": cluster,
            "duration_sum": dict(duration_sum),
            "majority_class": majority_class
        }

        merged_id += 1

    return merged_json

def filter_clusters_by_length_and_dominant_prefix(clusters, merged_json):
    """
    clusters: 事件簇列表（例如 [['skateboard_2','skateboard_3'], ['running_1'], ...]）
    merged_json: build_merged_event_json() 的输出结果

    返回：
        filtered_clusters —— 处理后的事件簇
    """

    # ========= 1) 先删掉长度 <= 3 的事件 =========
    valid_clusters = []
    for cluster in clusters:
        # 找到 merged_json 中对应的合并事件
        # merged_json key 类似 skateboard_merged_1
        prefix = cluster[0].split("_")[0]

        # 找到该 prefix 下对应的 merged_x
        merged_keys = [k for k in merged_json if k.startswith(prefix)]

        if not merged_keys:
            continue

        # 理论上一个 prefix 会有一个 merged_x，这里取第一个
        merged_key = merged_keys[0]
        period = merged_json[merged_key]["period"]

        if len(period) > 3:
            valid_clusters.append(cluster)
        # 否则被丢弃（持续太短）

    if not valid_clusters:
        return []

    # ========= 2) 统计每个前缀出现次数 =========
    prefix_count = {}
    for cluster in valid_clusters:
        pref = cluster[0].split("_")[0]
        prefix_count[pref] = prefix_count.get(pref, 0) + 1

    # 找到出现最多的前缀（异常行为）
    dominant_prefix = max(prefix_count, key=prefix_count.get)

    # ========= 3) 只保留 dominant_prefix 的事件簇 =========
    filtered = [
        c for c in valid_clusters
        if c[0].split("_")[0] == dominant_prefix
    ]

    return filtered

import os
import shutil

def rewrite_res_vehicle(res, vidname):
    """
    1. 把 res 的 key:
          car_x, cart_x, motorcycle_x
       全部改为 vehicle_1, vehicle_2, ...
    2. 同步修改文件夹:
       /crop/{vidname}/result/{old_key} → /crop/{vidname}/result/{new_key}

    返回 new_res（不修改原 res）
    """

    base_dir = f"/data0/data/yhc/new_folder/selfmodify/GroundingDINOresult/crop/{vidname}/result"
    VEHICLE_SET = {"car", "cart", "motorcycle"}

    new_res = {}
    vehicle_counter = 1
    rename_map = {}    # old → new

    # ==== 第一步：根据 res 的 key 重命名 ====
    for old_key, value in res.items():
        prefix = old_key.split("_")[0]

        if prefix in VEHICLE_SET:
            new_key = f"vehicle_{vehicle_counter}"
            vehicle_counter += 1
        else:
            new_key = old_key

        new_res[new_key] = value
        rename_map[old_key] = new_key

    # ==== 第二步：同步修改文件夹 ====
    for old_key, new_key in rename_map.items():

        if old_key == new_key:
            continue  # 不需要改的跳过

        old_folder = os.path.join(base_dir, old_key)
        new_folder = os.path.join(base_dir, new_key)

        if os.path.isdir(old_folder):
            # 如果 new_folder 存在，先删除或合并，这里选择删除旧目录防止冲突
            if os.path.exists(new_folder):
                shutil.rmtree(new_folder)

            shutil.move(old_folder, new_folder)
            print(f"📁 Rename folder: {old_key} → {new_key}")
        else:
            print(f"⚠️ Folder not found (skip): {old_folder}")

    print(f"✅ rewrite_res_vehicle({vidname}) 完成，共 {vehicle_counter-1} 个 vehicle 事件")

    return new_res



def clean_merged_events(merged_json, vid_name=None, clean_len=3):
    """
    输入：
        merged_json : { event_key : {"period": [...] } }
    
    返回：
        cleaned_json ：过滤后的 json
    """

    # 可选 logger
    logger = None
    if vid_name is not None:
        logger = get_logger(vid_name)

    def log(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    log("============== 🧹 开始事件过滤 ==============")
    log(f"输入事件数量：{len(merged_json)}")

    # ============================================================
    # 1. 删除 period ≤ 3 的事件
    # ============================================================
    short_events = []
    valid_events = {}

    for key, info in merged_json.items():
        period = info["period"]

        if len(period) > clean_len:
            valid_events[key] = info
        else:
            short_events.append(key)

    log("\n—— ❌ 删除持续 ≤ 3 帧的事件 ——")
    log(short_events if short_events else "无")

    if not valid_events:
        log("⚠️ 所有事件都太短，返回空。")
        return {}

    # ============================================================
    # 2. 统计每个前缀的总 period 帧数
    # ============================================================
    prefix_total_frames = {}

    for key, info in valid_events.items():
        pref = key.split("_")[0]
        period_len = len(info["period"])

        prefix_total_frames[pref] = prefix_total_frames.get(pref, 0) + period_len

    log("\n—— 📊 各前缀总帧数 ——")
    log(prefix_total_frames)

    # 找 period 帧数总和最大的前缀
    dominant_prefix = max(prefix_total_frames, key=prefix_total_frames.get)

    log(f"\n🎯 选出异常行为前缀（按帧数总和）：{dominant_prefix}")

    # ============================================================
    # 3. 只保留 dominant_prefix 的事件
    # ============================================================
    cleaned_json = {
        key: info
        for key, info in valid_events.items()
        if key.startswith(dominant_prefix)
    }

    removed_other_prefix = [
        key for key in valid_events
        if not key.startswith(dominant_prefix)
    ]

    log("\n—— ❌ 删除前缀不匹配的事件 ——")
    log(removed_other_prefix if removed_other_prefix else "无")

    # ============================================================
    # 4. 最终输出
    # ============================================================
    log("\n============== ✅ 最终保留事件 ==============")
    for key in cleaned_json:
        log(f"{key}  共 {len(cleaned_json[key]['period'])} 帧")

    return cleaned_json


import os

def clean_merged_events_continuity(merged_json, vid_name=None, clean_len=3):
    """
    输入：
        merged_json : { event_key : {"period": [...] } }
    
    返回：
        cleaned_json ：过滤后的 json
        
    核心逻辑变更为：基于【最大连续长度】筛选主异常，而非总帧数。
    """

    # --- 0. 辅助设置 ---
    # 模拟 logger (如果外部没有传入 get_logger，这里简单 print)
    logger = None
    if vid_name is not None:
        try:
            # 假设外部有这个函数，如果没有则忽略
            logger = get_logger(vid_name)
        except:
            pass

    def log(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    # 辅助函数：从路径提取帧号
    def get_frame_idx(path):
        try:
            # 假设路径格式为 .../0123.jpg 或 .../0123_obj.jpg
            filename = os.path.basename(path)
            frame_str = filename.split('.')[0].split('_')[0]
            return int(frame_str)
        except:
            return -1

    # 辅助函数：计算一组帧号中的最大连续长度
    def calculate_max_continuous_span(frame_list, tolerance=5):
        if not frame_list:
            return 0
        
        # 去重并排序
        sorted_frames = sorted(list(set(frame_list)))
        if not sorted_frames:
            return 0

        max_span = 0
        current_span = 0
        
        # 遍历计算连续性
        for i in range(len(sorted_frames)):
            if i == 0:
                # 第一帧本身算长度 1
                current_span = 1 
                continue
            
            diff = sorted_frames[i] - sorted_frames[i-1]
            
            # 如果帧号间隔在容忍度内，视为连续
            if diff <= tolerance:
                current_span += diff 
            else:
                # 断开了，结算上一段，重置
                max_span = max(max_span, current_span)
                current_span = 1
        
        # 结算最后一段
        max_span = max(max_span, current_span)
        return max_span

    log("============== 🧹 开始事件过滤 (连续性优先版) ==============")
    log(f"输入事件数量：{len(merged_json)}")

    # ============================================================
    # 1. 删除过短的单个事件 (Basic Filter)
    # ============================================================
    short_events = []
    valid_events = {}

    for key, info in merged_json.items():
        period = info["period"]
        if len(period) > clean_len:
            valid_events[key] = info
        else:
            short_events.append(key)

    log("\n—— ❌ 删除长度 ≤ {} 的碎片事件 ——".format(clean_len))
    log(short_events if short_events else "无")

    if not valid_events:
        log("⚠️ 所有事件都太短，返回空。")
        return {}

    # ============================================================
    # 2. 统计每个前缀的【最大连续长度】 (核心修改)
    # ============================================================
    # 结构: { "car": [所有car相关事件的帧号], "running": [所有running相关事件的帧号] }
    prefix_all_frames = {}

    # 2.1 收集所有帧号
    for key, info in valid_events.items():
        pref = key.split("_")[0]
        if pref not in prefix_all_frames:
            prefix_all_frames[pref] = []
        
        # 提取当前事件的所有帧号
        frames = [get_frame_idx(p) for p in info["period"]]
        prefix_all_frames[pref].extend(frames)

    # 2.2 计算连续性得分
    prefix_scores = {}
    log("\n—— 📊 各前缀连续性评分 (Max Continuous Span) ——")
    
#    定义总长度的权重系数 (建议 0.1 ~ 0.5 之间)
    # 0.2 意味着：每多出现 5 帧散乱的帧，相当于 1 帧连续帧的权重
    length_weight = 0.2 

    for pref, frames in prefix_all_frames.items():
        # 1. 基础分：最大连续跨度 (核心特征)
        # tolerance=2 表示容忍中间断开2帧
        max_span = calculate_max_continuous_span(frames, tolerance=2)
        
        # 2. 辅助分：总帧数 (总量特征)
        total_count = len(frames)
        
        # 3. 加权融合
        # 公式：Score = Max_Span + (Total_Count * Weight)
        final_score = max_span + (total_count * length_weight)
        
        prefix_scores[pref] = final_score
        
        log(f"  - {pref}: 最终分 {final_score:.1f} = 连续 {max_span} + 补偿 {total_count}x{length_weight}")
    # ============================================================
    # 3. 选出主异常并过滤
    # ============================================================
    if not prefix_scores:
        return {}

    # 找出分数最高的前缀
    dominant_prefix = max(prefix_scores, key=prefix_scores.get)
    max_score = prefix_scores[dominant_prefix]

    log(f"\n🎯 选出主异常前缀：【{dominant_prefix}】 (得分: {max_score})")

    # 只保留该前缀的事件
    cleaned_json = {
        key: info
        for key, info in valid_events.items()
        if key.startswith(dominant_prefix)
    }

    removed_other_prefix = [
        key for key in valid_events
        if not key.startswith(dominant_prefix)
    ]

    log("\n—— ❌ 删除非主异常事件 ——")
    log(removed_other_prefix if removed_other_prefix else "无")

    # ============================================================
    # 4. 最终输出
    # ============================================================
    log("\n============== ✅ 最终保留事件 ==============")
    for key in cleaned_json:
        log(f"{key}  共 {len(cleaned_json[key]['period'])} 帧")

    return cleaned_json



def filter_short(evidence_map, group_by_prefix=True, clean_len=3):
    """
    过滤掉 evidence 数量 ≤ 3 的事件。

    Args:
        evidence_map (dict): {key: [evidence_image_paths]}

    Returns:
        dict: 过滤后的 evidence_map
    """
    if group_by_prefix:
        filtered_map = {
            k: v for k, v in evidence_map.items()
            if len(v) > clean_len
        }
        return filtered_map
    else:
        return evidence_map
# ==============================================================
# 11. main 流程（你要的核心）
# ==============================================================
from typing import Dict, Any, List, Set

from typing import Dict, List, Set, Any

def filter_cart_overlaps_by_path(evidence_map_dict: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
    """
    根据路径重叠性清理 evidence_map。
    
    核心假设：evidence_map_dict 的值 (v) 直接就是路径列表，即 {key: [path1, path2, ...]}

    逻辑:
    1. 识别所有目标载具 (bicycle, car, etc.) 记录下的所有 Framename。
    2. 遍历所有 'cart' 记录，移除其路径中与载具 Framename 重叠的项 (保留原始路径)。
    3. 如果 'cart' 记录的列表变为空，则删除该 Key。

    Args:
        evidence_map_dict (Dict[str, List[Any]]): 原始记录字典。

    Returns:
        Dict[str, List[Any]]: 清理后的记录字典。
    """
    
    target_prefixes = ['bicycle', 'vehicle', 'motorcycle', 'car']

    # --- 辅助函数：提取用于比较的 Framename ---
    def extract_framename(path: str) -> str:
        """从完整路径中提取用于比较的 Framename (使用用户提供的分隔符逻辑)。"""
        filename = path.split("/")[-1]
        return filename.split("_")[0]
    
    # 1. 第一遍扫描：收集所有目标载具的 Framenames
    all_vehicle_framenames: Set[str] = set()
    
    for key, paths in evidence_map_dict.items(): # paths 现在就是 List[str]
        # 排除 'cart' 记录
        if key.startswith('cart'):
            continue
        
        # 检查 Key 是否属于目标载具类别
        if any(key.startswith(prefix) for prefix in target_prefixes):
            # paths 就是路径列表本身
            framenames = [extract_framename(path) for path in paths]
            all_vehicle_framenames.update(framenames)
            
    # 2. 第二遍扫描：过滤 Cart 记录
    filtered_map = evidence_map_dict.copy()
    keys_to_delete: List[str] = []

    for key, cart_paths in evidence_map_dict.items(): # cart_paths 就是路径列表本身
        if key.startswith('cart'):
            
            new_cart_paths: List[str] = []
            
            for original_path in cart_paths:
                framename = extract_framename(original_path)
                
                # 核心逻辑：如果 Framename 不在载具的 Framenames 集合中，则保留其原始路径
                if framename not in all_vehicle_framenames:
                    new_cart_paths.append(original_path)
            
            # A. 更新记录：直接将新的路径列表赋值给 Key
            filtered_map[key] = new_cart_paths
            
            # B. 检查是否需要删除
            if not new_cart_paths:
                keys_to_delete.append(key)
                
    # 3. 最终清理
    for key in keys_to_delete:
        del filtered_map[key]
        
    return filtered_map

def EMR(result_root, vid_name, version, mem_path, threshold = 0.9, folder=None):
    logger = get_logger(vid_name)
    group_by_prefix = True
    # ======== memory json ========
    try:
        res = json.load(open(mem_path))
    except:
        return
    # res = rewrite_res_vehicle(res, vid_name)
    
    # ======== evidence 根目录 ========
    base_folder = f"{result_root}/{vid_name}/{version}"

    # ======== 1. 收集所有 evidence 图片 ========
    evidence_map = collect_all_res_evidence(res, base_folder)
    # evidence_map = filter_cart_overlaps_by_path(evidence_map)

    evidence_map = filter_short(evidence_map, group_by_prefix=group_by_prefix, clean_len=2)
    # ======== 2. 平均 CLIP 特征 ========
    feat_dict = compute_avg_clip_features(evidence_map)

    # ======== 3. 视觉相似度矩阵 ========
    keys, sim_matrix = compute_similarity_matrix(feat_dict)

    # ======== 4. 中心帧矩阵 ========
    center_map = {k: get_center_frame(res[k]["period"]) for k in keys}
    N = len(keys)
    center_dist = np.zeros((N, N), int)

    for i in range(N):
        for j in range(N):
            center_dist[i, j] = abs(center_map[keys[i]] - center_map[keys[j]])

    # ======== 5. 事件长度 ========
    # event_length = {k: get_event_length(res[k]["period"]) for k in keys}

    # ======== 6. 融合相似度 ========
    sim_new, decay = fuse_similarity(sim_matrix, keys, res, sigma=50)

    # ======== 7. 根据 threshold 删除事件（不再使用 pairs） ========

    clusters = merge_events_strict(vid_name, keys, sim_new, threshold=0.85, group_by_prefix=group_by_prefix)
    print(clusters)
    merged_json = build_merged_event_json(clusters, res)

    # json.dump(merged_json, open("merged_events.json","w"), indent=2)
    cleaned_json = clean_merged_events(merged_json, vid_name, clean_len=3)
    json.dump(cleaned_json, open(f"{folder}/emr_memory_{vid_name}_{version}.json","w"), indent=2)


    new_cleaned_json = clean_merged_events_continuity(merged_json, vid_name, clean_len=3)
    json.dump(new_cleaned_json, open(f"{folder}/emr_new_2_memory_{vid_name}_{version}.json","w"), indent=2)

    # with open(f'{folder}/real_test_{version}.json', "w") as f:
    #     json.dump(
    #         json_real,
    #         f,
    #         indent=2
    #     )


# # ==============================================================
# # 12. 主入口
# # ==============================================================
# if __name__ == "__main__":
#     from logger import setup_logger, get_logger
#     VID_NAME = '01_0015'
#     VERSION = 'v10'
#     mem_path = f"/data0/data/yhc/new_folder/selfmodify/resource/result/{VID_NAME}/original_memory_{VID_NAME}_{VERSION}.json"
#     logger, log_file = setup_logger(VID_NAME, VERSION)

#     EMR(vid_name = VID_NAME, version=VERSION, mem_path=mem_path, 
#         threshold = 0.5, folder=f"/data0/data/yhc/new_folder/selfmodify/resource/result/{VID_NAME}")
