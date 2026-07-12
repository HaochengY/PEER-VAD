import pandas as pd
import numpy as np
import re
import os
import json
import sys
from tqdm import tqdm


# ====================================
# 工具函数
# ====================================

def extract_vid_and_frame_num(frame_str):
    m = re.match(r"(\d+_\d+)_(\d+)", str(frame_str))
    if m:
        return m.group(1), int(m.group(2))
    return None, None

def extract_test_prefix(filename):
    pattern = re.compile(r"(test_\d+)_(\d+)\.jpg", re.IGNORECASE)
    m = pattern.match(filename)
    if m:
        # m.group(1) 返回第一个捕获组的内容，即 'test_001'
        return m.group(1), int(m.group(2))
    else:
        return None, None
    
def sample_frames_by_cumsum(sub_df, ratio, score_col):
    frames = sub_df["frame"].values
    scores = sub_df[score_col].fillna(0).values.astype(float)
    csum = np.cumsum(scores)

    L = len(frames)
    if L == 0:
        return []
    if csum[-1] <= 0:
        return [frames[0]]

    N = max(1, int(L * ratio))
    target_vals = np.linspace(csum[0], csum[-1], N)
    idx = np.searchsorted(csum, target_vals)
    idx = np.clip(idx, 0, L - 1)

    return sorted(set(frames[idx]), key=lambda x: list(frames).index(x))


# ====================================
# SOTA 采样
# ====================================

def generate_sampled_predictions(
    dataset,
    sota_csv_path,
    caption_path,
    model_name="LGN-Netf",
    ratio=0.1,
):
    print(f"🔄 正在处理: {model_name} ...")

    sota_df = pd.read_csv(sota_csv_path)
    if model_name not in sota_df.columns:
        raise ValueError(f"{model_name} 不在 CSV 中")

    sota_df = sota_df[["frame", "label", model_name]].copy()
    sota_df[model_name] = sota_df[model_name].fillna(0).astype(float)
    if dataset == 'shanghaitech':
        extracted = sota_df["frame"].apply(lambda x: extract_vid_and_frame_num(x))
        sota_df["vid"] = [x[0] for x in extracted]
        sota_df["frame_num"] = [x[1] for x in extracted]
        sota_df = sota_df.dropna(subset=["vid", "frame_num"])
        sota_df = sota_df.sort_values(["vid", "frame_num"])
    elif dataset.lower() == 'ped2':
        extracted = sota_df["frame"].apply(lambda x: extract_test_prefix(x))
        sota_df["vid"] = [x[0] for x in extracted]
        sota_df["frame_num"] = [x[1] for x in extracted]
        sota_df = sota_df.dropna(subset=["vid", "frame_num"])
        sota_df = sota_df.sort_values(["vid", "frame_num"])
    sampled = []
    sample_stats = {}
    if model_name.lower() == "ar":
            print("🔍 检测到 model_name='ar'。跳过抽样，只保留预测值为 1.0 的帧。")
            
            # 筛选出预测值为 1 的帧
            filtered_df = sota_df[sota_df[model_name] >= 1.0].copy() # 使用 >= 1.0 覆盖 float 精度问题
            
            sampled.extend(filtered_df["frame"].tolist())
            
            # 统计每个视频保留的帧数
            if not filtered_df.empty:
                sample_stats = filtered_df.groupby("vid").size().to_dict()
            else:
                # 如果没有筛选出任何帧
                sample_stats = {vid: 0 for vid in sota_df["vid"].unique()}
    else:
        for vid, sub in sota_df.groupby("vid"):
            if vid == '12_0173':
                pass
            frames = sample_frames_by_cumsum(sub, ratio, model_name)
            sample_stats[vid] = len(frames)
            sampled.extend(frames)

    sampled = set(sampled)
    sota_df["sample_label"] = sota_df["frame"].apply(lambda x: 1 if x in sampled else 0)

    df_answer = pd.read_csv(caption_path)[["frame", "answer", "pred"]]
    df_final = df_answer.merge(sota_df[["frame", "label", "sample_label"]], on="frame", how="left")
    df_final["sample_label"] = df_final["sample_label"].fillna(0).astype(int)

    return df_final[["frame", "answer", "label", "sample_label"]], sample_stats


# ====================================
# Memory JSON 生成
# ====================================

def _get_tags_from_answer(row):
    """
    内部辅助函数：根据 answer 文本生成规则标签 (tags)
    """
    # 1. 基础预处理
    ans = str(row.get("answer", "")).lower()
    ans = ans.replace("carrying", "")
    
    if not ans:
        return []

    tags = []

    # 2. 提取 “riding a ...” 后面的名词
    match = re.search(r"riding\s+a\s+((?:[a-zA-Z0-9_\-]+\s*){1,5})", ans)
    if match:
        thing = match.group(1).strip()
        
        # 交通工具细分规则
        if any(x in thing for x in ['scooter', 'skateboard']):
            tags.append("skateboard")
        elif any(x in thing for x in ['unicycle', 'segway']):
            tags.append("segway")
        elif any(x in thing for x in ['bicycle', 'bike']):
            tags.append("bicycle")
        elif any(x in thing for x in ['motorcycle', 'motorbike']):
            tags.append("motorcycle")
        elif any(x in thing for x in ['cart', 'trolley']):
            tags.append("cart")
            ans = ans.replace("cart", "") # 特殊处理
        elif any(x in thing for x in ['tricycle']):
            tags.append("car")
        # else:
            # print("🔍 未分类对象:", thing) # 调试用

    # 🎯 1. 交通工具类 (全局匹配补充)
    # (a) 滑板/滑板车
    if re.search(r"riding\s+(a\s+)?scooter", ans) or "scooter" in ans or "skateboard" in ans:
        tags.append("skateboard")
    
    # (b) 摩托车
    if "motorcycle" in ans:
        tags.append("motorcycle")
    
    # (c) 平衡车
    if "segway" in ans:
        tags.append("segway")
    
    # (d) 购物车/推车
    if "cart" in ans:
        tags.append("cart")
        ans = ans.replace("cart", "")

    # (e) 汽车类 (包含三轮车)
    if any(x in ans for x in ["car", "vehicle", "truck", "bus", "van", 'tricycle']):
        tags.append("car")

    # 🎯 2. 动作类
    # 奔跑类
    if any(x in ans for x in ["running", "jogging", "hurry"]):
        tags.append("posture")
    
    # 姿态类 (躺、弯腰、蹲)
    if any(x in ans for x in ["lying", "bending", "squatting"]):
        tags.append("posture")
    
    # 暴力/互动类
    if any(x in ans for x in ["fighting", "kicking", "pushing", "punching", "hitting", "attacking"]):
        tags.append("posture")
    
    # 攀爬
    if "climbing" in ans:
        tags.append("posture")
    
    # 跳跃
    if any(x in ans for x in ["jumping", "leaping", "hopping"]):
        tags.append("posture")
    
    # 摔倒
    if any(x in ans for x in ["falling", "fall"]):
        tags.append("posture")

    # 🎯 3. 兜底策略
    if not tags:
        tags.append("unknown")
        
    return list(set(tags))


def generate_benchmark_memory_json(
    input_csv_path,
    benchmark_name="LGN-Netf",
    version="1",
    frame_root_dir="/data1/yhc/dataset/shanghaitech/testing/frames",
    dataset="shanghaitech"
):
    output_root_dir=f"/data0/data/yhc/new_folder/selfmodify/benchmark_memory/{dataset}"
    
    df = pd.read_csv(input_csv_path)
    df = df[df["sample_label"] == 1].copy()
    df["rule_list"] = df.apply(_get_tags_from_answer, axis=1)
    if dataset == 'shanghaitech':
        df["prefix"] = df["frame"].str.extract(r"^([0-9]+_[0-9]+)")
    elif dataset.lower() == 'ped2':
        df["prefix"] = df["frame"].str.extract(r"^(test_[0-9]+)")
    save_dir = os.path.join(output_root_dir, f"{benchmark_name}_mem_{version}")
    os.makedirs(save_dir, exist_ok=True)

    for vid, sub in tqdm(df.groupby("prefix"), desc="Saving JSON"):
        video_res = {}
        video_dir = os.path.join(frame_root_dir, vid)

        for _, row in sub.iterrows():
            fname = row["frame"].split("_")[-1]
            fpath = os.path.join(video_dir, fname)
            video_res[fpath] = {
                "appearance": "arbitrary",
                "action": row["rule_list"],
                "desc": row["answer"]
            }

        json_path = os.path.join(save_dir, f"{benchmark_name}_res_{vid}.json")
        json.dump(video_res, open(json_path, "w"), indent=2)

    print(f"✅ Memory JSON saved at: {save_dir}")


# ====================================
# 直接运行模式（无 CLI 参数时执行）
# ====================================

def run_direct():
    print("⚡ 运行 Direct 模式（无命令参数）")

    model_name = "AR"
    version = "1"
    dataset = 'Ped2'

    df_final, stats = generate_sampled_predictions(
        dataset=dataset,
        sota_csv_path=f"/data0/data/yhc/SOTAs/{dataset}/{dataset}_merged_sota.csv",
        caption_path=f"/data0/data/yhc/SOTAs/{dataset}/{dataset}_caption.csv",
        model_name=model_name,
        ratio=0.1,
    )

    out_csv = f"/data0/data/yhc/new_folder/selfmodify/sota_sampled/{model_name}_{dataset}.csv"
    df_final.to_csv(out_csv, index=False)
    print(f"📄 Direct 模式 CSV 输出：{out_csv}")

    generate_benchmark_memory_json(
        input_csv_path=out_csv,
        benchmark_name=model_name,
        version=version,
        dataset=dataset

    )

# ====================================
# CLI 入口
# ====================================

def main_cli():
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", "-m", required=True)
    parser.add_argument("--mem_version", "-v", required=True)
    parser.add_argument("--dataset", "-d", default='shanghaitech')

    parser.add_argument("--ratio", "-r", type=float, default=0.1)

    args = parser.parse_args()

    df_final, stats = generate_sampled_predictions(
        dataset=args.dataset,
        sota_csv_path=f"/data0/data/yhc/SOTAs/{args.dataset}/{args.dataset}_merged_sota.csv",
        caption_path=f"/data0/data/yhc/SOTAs/{args.dataset}/{args.dataset}_caption.csv",
        model_name=args.model,
        ratio=args.ratio,
    )
    print(stats)

    out_csv = f"/data0/data/yhc/new_folder/selfmodify/sota_sampled/{args.model}_{args.dataset}.csv"
    df_final.to_csv(out_csv, index=False)
    generate_benchmark_memory_json(
        input_csv_path=out_csv,
        benchmark_name=args.model,
        version=args.mem_version,
        frame_root_dir='data1/yhc/dataset/Ped2/testing/frames',
        dataset=args.dataset
    )


# ====================================
# 程序入口
# ====================================

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main_cli()         # 👉 有参数 → CLI
    else:
        run_direct()       # 👉 无参数 → 直接运行
