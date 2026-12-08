from paths import DATA_ROOT, DINO_PYTHON, DINO_ROOT
from logger import get_logger
import os
import shutil
import time
import json
import subprocess


def build_grounding_command(img_path, query, save_name, output_dir):
    """Keep paths and prompts as separate arguments, including spaces and braces."""
    return [
        DINO_PYTHON,
        os.path.join(DINO_ROOT, "demo", "inference_on_a_image.py"),
        "-c", os.path.join(DINO_ROOT, "groundingdino", "config", "GroundingDINO_SwinT_OGC.py"),
        "-p", os.path.join(DINO_ROOT, "weights", "groundingdino_swint_ogc.pth"),
        "-i", img_path, "-o", output_dir, "-t", query, "-n", save_name,
    ]


def invoke_grounding(img_path, query, save_name, output_dir):
    """Run the configured crop adapter; failed inference is not a negative result."""
    environment = os.environ.copy()
    existing_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(p for p in [existing_path, DINO_ROOT] if p)
    environment["MPLBACKEND"] = "Agg"
    environment.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2")
    subprocess.run(
        build_grounding_command(img_path, query, save_name, output_dir),
        env=environment,
        check=True,
    )

def run_grounding(img_path, VID_NAME, CROP_DIR, STATS, frame_name, qs="Person", appearance="anomaly"):
    # clear_crop_dir()
    logger = get_logger(VID_NAME)

    # 1. Define the cache directory before it is used below.
    tmp_frame_evidence_dir = os.path.join(CROP_DIR, 'cache')
    os.makedirs(tmp_frame_evidence_dir, exist_ok=True)

    # 2. Define the negative-detection cache file path.
    no_detection_json_path = os.path.join(CROP_DIR, 'no_detections.json')

    # 3. Skip a frame if a previous attempt cached an empty detection.
    if os.path.exists(no_detection_json_path):
        try:
            with open(no_detection_json_path, 'r') as f:
                no_det_data = json.load(f)
            # Check whether this frame is cached for the current query/action.
            if qs in no_det_data and frame_name in no_det_data[qs]:
                logger.info(f"⏭️ [Cache Hit] Skipping {qs} for {frame_name}: Previously detected as empty.")
                return
        except Exception as e:
            logger.warning(f"Failed to read no_detection_cache: {e}")

    # Grounding paths and arguments are handled by invoke_grounding.
    frame_evidence_dir = os.path.join(CROP_DIR, appearance)
    os.makedirs(frame_evidence_dir, exist_ok=True)
    
    logger.debug(f"Trying to find cache from track folder: {frame_evidence_dir}")
    logger.debug(f"No cache from track folder: {frame_evidence_dir}")
    
    crop_name = qs.lower()
    # The temporary evidence directory has already been defined above.
    
    logger.debug(f"Trying to find all cache from track folder: {tmp_frame_evidence_dir}")
    cached_img = []
    
    # Check for positive cached detections from previous attempts.
    for file in os.listdir(tmp_frame_evidence_dir):
        if file.startswith(frame_name) and f'dino_{crop_name}' in file:
            cached_img.append(file)
            
    if len(cached_img) > 0:
        logger.info(f"Found {len(cached_img)} cached crop: {os.path.join(tmp_frame_evidence_dir, cached_img[0])}.")
        return

    logger.info(f"No cached crop from {tmp_frame_evidence_dir}.")
    
    # Run the model
    logger.info(f"Running with question:{qs}")
    dino_start_time = time.time()
    STATS["INVOKE_DINO"] += 1
    try:
        invoke_grounding(
            img_path, qs, os.path.join(tmp_frame_evidence_dir, str(frame_name)),
            f"{DATA_ROOT}/shanghaitech/selfmodify",
        )
    finally:
        STATS["DINO_TIME"] += time.time() - dino_start_time

    # Check the generated results again
    cached_img = [] # Reset the list
    for file in os.listdir(tmp_frame_evidence_dir):
        # Rescan the directory after inference.
        if file.startswith(frame_name) and f'dino' in file: # Use a broader match here, or retain the stricter f'dino_{qs}' match.
             # Check for a generated DINO file belonging to the current frame.
             if qs.lower() in file.lower(): # Require the requested category in the file name.
                cached_img.append(file)

    if len(cached_img) > 0:
        logger.info(f"Generate {len(cached_img)} crop: {tmp_frame_evidence_dir}.")
    else:
        logger.info(f"GroundingDINO found no detections for {qs}.")
        
        # 4. Record an empty detection in JSON if no files were generated.
        try:
            current_data = {}
            # Reload before writing to reduce accidental overwrites; this is not an atomic concurrency guarantee.
            if os.path.exists(no_detection_json_path):
                with open(no_detection_json_path, 'r') as f:
                    current_data = json.load(f)
            
            # Initialize this key
            if qs not in current_data:
                current_data[qs] = []
            
            # Add the frame if it is not already present.
            if frame_name not in current_data[qs]:
                current_data[qs].append(frame_name)
                
                # Write the file
                with open(no_detection_json_path, 'w') as f:
                    json.dump(current_data, f, indent=4)
                logger.debug(f"📝 Recorded empty detection for {qs} in frame {frame_name}")
                
        except Exception as e:
            logger.error(f"Failed to update no_detection_cache: {e}")
            
        return
