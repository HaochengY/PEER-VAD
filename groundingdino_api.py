from logger import get_logger
import os
import shutil
import time

def run_grounding(img_path, VID_NAME, CROP_DIR, STATS, frame_name, qs="Person", appearance="anomaly"):
    # clear_crop_dir()
    logger = get_logger(VID_NAME)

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
    # for file in os.listdir(frame_evidence_dir):
        # if file == f"{frame_name}.jpg":
        #     logger.info(f"Found existing crop: {os.path.join(frame_evidence_dir, file)}, skipping grounding.")
        #     return file
    logger.debug(f"No cache from track folder: {frame_evidence_dir}")
    tmp_name = qs.lower()
    tmp_frame_evidence_dir = os.path.join(CROP_DIR, 'cache')
    os.makedirs(tmp_frame_evidence_dir, exist_ok=True)
    logger.debug(f"Trying to find all cache from track folder: {tmp_frame_evidence_dir}")
    cached_img = []
    for file in os.listdir(tmp_frame_evidence_dir):
        if file.startswith(frame_name) and 'dino' in file:
            cached_img.append(file)
    if len(cached_img) > 0:
        logger.info(f"Found {len(cached_img)} cached crop: {os.path.join(tmp_frame_evidence_dir, file)}.")
        # for img_name in cached_img:
        #     src = os.path.join(tmp_frame_evidence_dir, img_name)
        #     dst = os.path.join(frame_evidence_dir, img_name)  # 可以换成其他目标路径
        #     try:
        #         shutil.copy(src, dst)
        #         logger.debug(f"Copied cached image: {src} → {dst}")
        #     except Exception as e:
        #         logger.error(f"❌ Failed to copy {img_name}: {e}")
        return
    logger.info(f"No cached crop from {tmp_frame_evidence_dir}.")
    
    logger.info(f"Running with question:{qs}")
    cmd = GROUNDING_CMD_TEMPLATE.format(img_path=img_path, qs=qs, save_name=os.path.join(tmp_frame_evidence_dir, f"{frame_name}"))
    dino_start_time = time.time()
    os.system(cmd)
    STATS["INVOKE_DINO"] += 1
    STATS["DINO_TIME"] += (time.time() - dino_start_time)

    for file in os.listdir(tmp_frame_evidence_dir):
        if file.startswith(frame_name) and 'dino' in file:
            cached_img.append(file)
    if len(cached_img) > 0:
        logger.info(f"Generate {len(cached_img)} crop: {tmp_frame_evidence_dir}.")
        # for img_name in cached_img:
        #     src = os.path.join(tmp_frame_evidence_dir, img_name)
        #     dst = os.path.join(frame_evidence_dir, img_name)  # 可以换成其他目标路径
        #     try:
        #         shutil.copy(src, dst)
        #         logger.info(f"Copied cached image: {src} → {dst}")
        #     except Exception as e:
        #         logger.error(f"❌ Failed to copy {img_name}: {e}")
        return



