from logger import get_logger
import os
import shutil
import time
import json

def run_grounding(img_path, VID_NAME, CROP_DIR, STATS, frame_name, qs="Person", appearance="anomaly"):
    # clear_crop_dir()
    logger = get_logger(VID_NAME)

    # 1. 【修改】提前定义缓存目录，确保后续逻辑可用
    tmp_frame_evidence_dir = os.path.join(CROP_DIR, 'cache')
    os.makedirs(tmp_frame_evidence_dir, exist_ok=True)

    # 2. 【新增】定义负样本缓存文件路径
    no_detection_json_path = os.path.join(CROP_DIR, 'no_detections.json')

    # 3. 【新增】检查负样本缓存：如果之前已经跑过且没结果，直接跳过
    if os.path.exists(no_detection_json_path):
        try:
            with open(no_detection_json_path, 'r') as f:
                no_det_data = json.load(f)
            # 检查当前 qs (action) 下是否包含当前帧
            if qs in no_det_data and frame_name in no_det_data[qs]:
                logger.info(f"⏭️ [Cache Hit] Skipping {qs} for {frame_name}: Previously detected as empty.")
                return
        except Exception as e:
            logger.warning(f"Failed to read no_detection_cache: {e}")

    GROUNDING_CMD_TEMPLATE = (
        "export PYTHONPATH=$PYTHONPATH:/data0/data/yhc/paper_fuxian/GroundingDINO && "
        "MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=0,1,2 "
        "/data0/data/yhc/miniconda3/envs/dino_cuda11/bin/python "
        "/data0/data/yhc/paper_fuxian/GroundingDINO/demo/inference_on_a_image.py "
        "-c /data0/data/yhc/paper_fuxian/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py "
        "-p /data0/data/yhc/paper_fuxian/GroundingDINO/weights/groundingdino_swint_ogc.pth "
        "-i '{img_path}' "
        "-o '/data1/yhc/dataset/shanghaitech/selfmodify' "
        "-t '{qs}' "
        "-n '{save_name}' "
    )
    
    frame_evidence_dir = os.path.join(CROP_DIR, appearance)
    os.makedirs(frame_evidence_dir, exist_ok=True)
    
    logger.debug(f"Trying to find cache from track folder: {frame_evidence_dir}")
    logger.debug(f"No cache from track folder: {frame_evidence_dir}")
    
    crop_name = qs.lower()
    # tmp_frame_evidence_dir 已经在上面定义过了
    
    logger.debug(f"Trying to find all cache from track folder: {tmp_frame_evidence_dir}")
    cached_img = []
    
    # 检查是否有正样本缓存（即之前跑出结果的图片）
    for file in os.listdir(tmp_frame_evidence_dir):
        if file.startswith(frame_name) and f'dino_{crop_name}' in file:
            cached_img.append(file)
            
    if len(cached_img) > 0:
        logger.info(f"Found {len(cached_img)} cached crop: {os.path.join(tmp_frame_evidence_dir, cached_img[0])}.")
        return

    logger.info(f"No cached crop from {tmp_frame_evidence_dir}.")
    
    # 运行模型
    logger.info(f"Running with question:{qs}")
    cmd = GROUNDING_CMD_TEMPLATE.format(img_path=img_path, qs=qs, save_name=os.path.join(tmp_frame_evidence_dir, f"{frame_name}"))
    dino_start_time = time.time()
    os.system(cmd)
    STATS["INVOKE_DINO"] += 1
    STATS["DINO_TIME"] += (time.time() - dino_start_time)

    # 再次检查生成结果
    cached_img = [] # 重置列表
    for file in os.listdir(tmp_frame_evidence_dir):
        # 注意：这里逻辑稍微调整了一下，确保重新扫描目录
        if file.startswith(frame_name) and f'dino' in file: # 稍微放宽一点检查，或者保持原样 f'dino_{qs}'
             # 简单的 check 是否生成了含有 dino 关键字且属于该帧的文件
             if qs.lower() in file.lower(): # 确保是对应类别的图
                cached_img.append(file)

    if len(cached_img) > 0:
        logger.info(f"Generate {len(cached_img)} crop: {tmp_frame_evidence_dir}.")
    else:
        logger.info(f"groungdingDINO没找到{qs}")
        
        # 4. 【新增】如果没有生成任何文件，记录到 JSON 中
        try:
            current_data = {}
            # 重新读取以防止覆盖其他进程的写入（简单的并发安全）
            if os.path.exists(no_detection_json_path):
                with open(no_detection_json_path, 'r') as f:
                    current_data = json.load(f)
            
            # 初始化该 key
            if qs not in current_data:
                current_data[qs] = []
            
            # 如果该帧不在列表中，则添加
            if frame_name not in current_data[qs]:
                current_data[qs].append(frame_name)
                
                # 写入文件
                with open(no_detection_json_path, 'w') as f:
                    json.dump(current_data, f, indent=4)
                logger.debug(f"📝 Recorded empty detection for {qs} in frame {frame_name}")
                
        except Exception as e:
            logger.error(f"Failed to update no_detection_cache: {e}")
            
        return