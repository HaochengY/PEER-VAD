import json
import glob
import os
from datetime import datetime
from logger import get_logger
from PIL import Image

# Assumed dependency.
from qwen_api import *
from model.track_state import TrackState

class PersistentCache:
    """
    Core I/O optimization: a context manager.
    Read JSON on entry and automatically save changed data on exit.
    """
    def __init__(self, file_path, logger=None):
        self.file_path = file_path
        self.data = {}
        self.modified = False
        self.logger = logger

    def __enter__(self):
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, 'r') as f:
                    self.data = json.load(f)
            except json.JSONDecodeError:
                if self.logger: 
                    self.logger.warning(f"JSON broken: {self.file_path}, reset empty.")
                self.data = {}
        else:
            self.data = {}
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Save only when data is marked as modified and no exception occurred.
        if self.modified and exc_type is None:
            os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
            with open(self.file_path, 'w') as f:
                json.dump(self.data, f, indent=2, sort_keys=True)
            if self.logger: 
                self.logger.info(f"💾 Cache saved batch updates to {self.file_path}")

    def get(self, key, subkey=None, default=None):
        if key not in self.data:
            return default
        if subkey:
            return self.data[key].get(subkey, default)
        return self.data[key]

    def set(self, key, subkey, value):
        """Set a value and mark the cache as modified."""
        if key not in self.data:
            self.data[key] = {}
        
        # Mark modified only when the value actually changes, avoiding unnecessary I/O.
        if self.data[key].get(subkey) != value:
            self.data[key][subkey] = value
            self.modified = True

class AnomalyDetector:
    def __init__(self, vid_name, model, yolo_model, tokenizer, processor, stats, speed_dict_path):
        self.vid_name = vid_name
        self.logger = get_logger(vid_name)
        self.model = model
        self.yolo_model = yolo_model
        self.tokenizer = tokenizer
        self.processor = processor
        self.stats = stats
        if speed_dict_path and os.path.exists(speed_dict_path):
            self.speed_dict = json.load(open(speed_dict_path))
        else:
            self.speed_dict = {}
        self.results_cache = {}

        # Strategy configuration: separate detection parameters by class.
        self.strategies = {
            'bicycle': {'qs': ['Is the person in this image riding a bicycle?'], 
                        'th': 0.7},
            'segway':  {'qs': ['Is the person riding a segway?', 'Is the person riding a unicycle?'], 
                        'th': 0.6},
            'cart':       {'qs': ['Is the person in this image walking with a trolley or cart?'], 
                           'th': 0.6},
            # Posture uses separate handling; this entry is provided as a reference.
            'posture':    {'qs': [f"Is the person in this image {act}?" for act in ['fighting', 'jumping', 'kicking', 'falling', 'squatting']], 
                           'th': 0.6},
            'skateboard': {'qs': ['Is the person skateboarding? Check strictly for a board with wheels.'], 'th': 0.6},
            'vehicle': {'qs': ['Is there a vehicle?'], 'th': 0.65},
            'motorcycle': {'qs': ['Is there a motorcycle?'], 'th': 0.65},

       
        }

    def get_cached_result(self, frame_name, action):
        """
        Try to retrieve a cached result.
        Return None if frame_name or action does not exist.
        """
        # Use get(key, {}) for safe access without KeyError.
        return self.results_cache.get(frame_name, {}).get(action, None)

    def cache_result(self, frame_name, action, result):
        """
        Store the result in a nested structure.
        """
        # 1. Ensure the frame-level dictionary exists.
        if frame_name not in self.results_cache:
            self.results_cache[frame_name] = {}
            
        # 2. Store the result for the action.
        self.results_cache[frame_name][action] = result



    def _call_vqa(self, img_path, question):
        """Wrapper for the underlying model call."""
        # Call yes_no_probability_and_answer here.
        try:
            result = yes_no_probability_and_answer(
                model=self.model, tokenizer=self.tokenizer, processor=self.processor,
                image_path=img_path, question=question, STATS=self.stats, lang="en"
            )
            return float(result.get('Yes', 0.0))
        except Exception as e:
            self.logger.error(f"VQA Error on {img_path}: {e}")
            return 0.0

    def _compare_faces(self, img1_path, img2_path):
        """
        Compute face similarity with separate caching.
        Resize both images to (512, 512), concatenate them, and evaluate them with VQA.
        """
        # 1. Prepare the base paths.
        # For img1_path .../crop/01_0055/face_1.jpg, base_dir is .../crop/01_0055.
        base_dir = os.path.dirname(os.path.dirname(img1_path))
        cache_path = os.path.join(base_dir, "similarity_cache.json")
        similarity_dir = os.path.join(base_dir, "similarity")
        
        img1_name = os.path.splitext(os.path.basename(img1_path))[0]
        img2_name = os.path.splitext(os.path.basename(img2_path))[0]
        key = f"{img1_name}_vs_{img2_name}.jpg"

        # 2. Manage the cache with a context manager.
        with PersistentCache(cache_path, self.logger) as cache:
            # --- Try the cache ---
            cached_sim = cache.get(key, 'similarity')
            
            if cached_sim is not None:
                cached_path = cache.get(key, 'path')
                self.logger.info(f"[compare faces] ⚡️ Cache hit: {cached_path} similarity: {cached_sim}")
                return cached_path, cached_sim
            
            # --- Cache miss: compute the result ---
            target_path = os.path.join(similarity_dir, key)
            
            # Ensure the output directory exists.
            os.makedirs(similarity_dir, exist_ok=True)
            
            # (1) Image processing: resize + concatenate.
            try:
                resize_to = (512, 512)
                img1 = Image.open(img1_path).convert("RGB").resize(resize_to)
                img2 = Image.open(img2_path).convert("RGB").resize(resize_to)
                
                w, h = resize_to
                concat = Image.new("RGB", (w * 2, h))
                concat.paste(img1, (0, 0))
                concat.paste(img2, (w, 0))
                
                # Save the concatenated image.
                concat.save(target_path)
            except Exception as e:
                self.logger.error(f"❌ Image processing failed: {e}")
                return None, 0.0

            # (2) Call the large model.
            q = "Please carefully compare whether these two people depict the **same person**. According to the color of their shirt or pants."
            similarity = self._call_vqa(target_path, q)
            self.logger.info(f"[compare faces] 🆕 Computation complete: {target_path} similarity: {similarity:.3f}")

            # (3) Write to the cache (PersistentCache requires set rather than subscript assignment).
            cache.set(key, 'similarity', similarity)
            cache.set(key, 'path', target_path)
            cache.set(key, 'generated_time', str(datetime.now()))
            
            return target_path, similarity

    def _verify_identity(self, dataset, curr_img_path, state: TrackState):
        """
        Identity verification using competing candidate sequences and global deduplication.
        """
        # 1. Initialize.
        if not state.is_tracking:
            self.logger.info(f"🆕 [ReID] Initializing identity anchor: {os.path.basename(curr_img_path)}")
            state.initialize(curr_img_path)
            return [curr_img_path]

        # === 🔥 Global duplicate check ===
        # If this image is already in State, either as an Anchor or a Candidate,
        # it does not need to be processed again.
        # If it is a Candidate, return False: it has not won and is not yet a successful ReID match.
        if state.contains(curr_img_path):
            # self.logger.info(f"   -> 🛑 The path already exists in the state; skipping duplicate processing.")
            
            # Special case: return True if it is the Anchor itself.
            if curr_img_path == state.anchor_path:
                return [curr_img_path]
            
            # Return False for a Candidate member that is still being evaluated.
            return None

        # 2. Try matching the current Anchor first.
        _, sim_main = self._compare_faces(curr_img_path, state.anchor_path)
        
        SIM_TH_MAIN = 0.6     
        SIM_TH_CANDIDATE = 0.5 


        if sim_main >= SIM_TH_MAIN:
            self.logger.info(f"✅ [ReID] Identity matched (Sim: {sim_main:.2f})")
            state.confirm_match() # Clear all candidate queues.
            state.anchor_path = curr_img_path # Update the anchor.
            return [curr_img_path]

        # 3. If matching fails, compare the competing candidate sequences.
        # self.logger.info(f"⚠️ [ReID] Anchor mismatch (Sim: {sim_main:.2f}); comparing candidate sequences...")
        if dataset == 'shanghaitech':
            heads = state.get_candidate_heads() 
            
            best_idx = -1
            best_sim = -1.0

            for idx, head_path in heads:
                # No head_path == curr_img_path check is needed; state.contains above already handles duplicates.
                _, sim = self._compare_faces(curr_img_path, head_path)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

            # A. Found a matching identity: join an existing queue.
            if best_idx != -1 and best_sim >= SIM_TH_CANDIDATE:
                
                self.logger.info(f"   -> 🔗 Joining candidate queue #{best_idx} (Sim: {best_sim:.2f})")
                
                winning_list = state.append_to_candidate(best_idx, curr_img_path)
                
                if winning_list:
                    self.logger.warning(f"👑 [ReID] Candidate queue #{best_idx} won! Recovered {len(winning_list)} frames!")
                    self.logger.warning(winning_list)

                    state.anchor_path = winning_list[-1] # Update the anchor.
                    
                    return winning_list # 🔥 Return all recovered matching frames.
                else:
                    return None

            # B. No identity matches: create a new queue.
            else:
                self.logger.info(f"   -> 🚩 No identity matches (Max Sim: {best_sim:.2f}); creating a new queue.")
                state.create_new_candidate(curr_img_path)
                return None
        else:
            return None
        
    def detect_single_crop(self, img_path, check_type, cache_manager):
        """
        Simplified version: only compute/read VQA scores; do not process prev_evidence.
        """
        # 1. Read the cache.
        raw_score = cache_manager.get(img_path, check_type)
        if raw_score is not None:
            return raw_score

        # 2. Compute the score.
        raw_score = 0.0
        if check_type in self.strategies:
            cfg = self.strategies[check_type]
            max_conf = 0.0
            for q in cfg['qs']:
                conf = self._call_vqa(img_path, q)
                self.logger.info("calling vqa...")
                if conf > max_conf: max_conf = conf
                if max_conf > cfg['th']: break
            raw_score = max_conf
        
        # 3. Write to the cache.
        cache_manager.set(img_path, check_type, raw_score)
        # self.logger.info(f"Computed new score: {os.path.basename(img_path)} = {raw_score:.4f}")
        
        return raw_score
    
    
    def process_frame(self, dataset, frame_evidence_dir, img_name, check_type, state: TrackState, 
                      grounding_prompt, check_optical, check_yolo):
        """
        Main entry point:
        Support multiple detection stages (for example, check Segway first, then Posture if not found).
        
        Returns:
            found (bool): Whether detection succeeded.
            state (TrackState): Updated state.
            evidence (list): List of evidence images.
            score (float): Score.
            detected_type (str): Final detected action type (for example, posture was requested but segway was detected).
        """
        # =======================================================
        # 1. Prepare the evidence list.
        # =======================================================
        evidence_list_tmp = sorted(glob.glob(os.path.join(frame_evidence_dir, f"{img_name}_[0-9]*.jpg")))
        evidence_list = [item for item in evidence_list_tmp if f'dino_{grounding_prompt}' in item]
        
        if check_optical:
            optical_tmp = sorted(glob.glob(os.path.join(frame_evidence_dir, f"{img_name}_*.jpg")))
            optical_evidence_list = [item for item in optical_tmp if 'optical' in item]
            self.logger.info(f"[{check_type}] Added {len(optical_evidence_list)} optical crops.")
            evidence_list += optical_evidence_list
        
        if check_yolo:
            yolo_tmp = sorted(glob.glob(os.path.join(frame_evidence_dir, f"{img_name}_*.jpg")))
            yolo_evidence_list = [item for item in yolo_tmp if 'yolo' in item]
            self.logger.info(f"[{check_type}] Added {len(yolo_evidence_list)} YOLO crops.")
            evidence_list += yolo_evidence_list
        # ❌ Early return: include the fifth return value (the requested check_type by default).
        if not evidence_list:
            return False, state, None, 0.0, check_type
        else:
            if dataset == 'Ped2' and grounding_prompt == 'bicycle':
                return True, state, evidence_list[0], 0.7, check_type

        # =======================================================
        # 2. Build the detection queue.
        # =======================================================
        if check_optical and check_type == 'posture':
            check_queue = ['segway', "motorcycle", 'posture']
        else:
            check_queue = [check_type]
        
        if check_type == 'skateboard':
            check_queue = ['motorcycle', 'skateboard']

        self.logger.info(f"Processing Order: {check_queue} | Total Images: {len(evidence_list)}")

        global_max_score = 0.0
        # Track which type produced the highest score for the failure return value.
        type_for_max_score = check_type 
        
        # =======================================================
        # 3. Run each detection stage.
        # =======================================================
        json_path = os.path.join(frame_evidence_dir, 'anomaly_cache_2.json').replace("cache/", "")

        with PersistentCache(json_path, self.logger) as cache_mgr:
            
            for current_type in check_queue:
                # --- A. Initial screening ---
                candidates = [] 
                threshold = self.strategies.get(current_type, {}).get('th', 0.7)

                for evidence_path in evidence_list:
                    score = self.detect_single_crop(evidence_path, current_type, cache_mgr)
                    
                    # Record the overall highest score and its type.
                    if score > global_max_score:
                        global_max_score = score
                        type_for_max_score = current_type # Record the type that produced the highest score.
                    self.logger.info(f"   -> [{current_type}] Hit: {os.path.basename(evidence_path)} Score: {score:.4f}")
                        
                    if score >= threshold:
                        candidates.append((evidence_path, score))

                if not candidates:
                    continue

                # --- B. Sort ---
                candidates.sort(key=lambda x: x[1], reverse=True)

                # --- C. Refine candidates (ReID) ---
                needs_reid = current_type in ['skateboard', 'posture']
                
                found_target = False
                best_path = None
                best_score = 0.0
                found_evidence_list = []

                if needs_reid:
                    for cand_path, cand_score in candidates[:2]:
                        reid_result = self._verify_identity(dataset, cand_path, state)
                        if reid_result:
                            found_target = True
                            best_path = cand_path
                            best_score = cand_score
                            found_evidence_list = reid_result
                            break 
                else:
                    best_path, best_score = candidates[0]
                    found_target = True
                    found_evidence_list = [best_path]
                    if not state.is_tracking:
                        state.initialize(best_path)

                # --- D. Determine success ---
                if found_target:
                    self.logger.info(f"🏆 Detected [{current_type}]: {os.path.basename(best_path)} (Score: {best_score:.4f})")
                    
                    # ✅ Return current_type as the fifth value.
                    # Tell the caller that the actual detected type was 'segway'.
                    return True, state, found_evidence_list, best_score, current_type

        # =======================================================
        # 4. Final fallback.
        # =======================================================
        self.logger.info(f"❌ Nothing found in {check_queue}. Max Score was: {global_max_score:.4f} (from {type_for_max_score})")
        
        # ✅ Even on failure, return the type that produced the highest score.
        # (Alternatively, return the original check_type if required by the application.)
        return False, state, None, global_max_score, type_for_max_score