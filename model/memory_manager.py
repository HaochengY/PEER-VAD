from utils import *
from groundingdino_api import *
from checker import *
import re
import itertools
from logger import get_logger
import traceback
import os
import shutil  # Import shutil for file operations.
from datetime import datetime  # <--- Newly added import.

class MemoryManager:
    def __init__(self, vid_name, benchmark, version, 
                 result_root,
                 resume=False):
        self.vid_name = vid_name
        self.version = version
        self.save_dir = os.path.join(result_root, vid_name, version)
        os.makedirs(self.save_dir, exist_ok=True)
        self.memory_path = os.path.join(self.save_dir, f"original_memory_{vid_name}_{version}.json")
        
        if resume:
            print(f"🔄 Resuming memory from {self.memory_path}")
            self.memory = self._load_memory()
        else:
            print(f"✨ Starting fresh run for {vid_name}. Clearing old data.")
            self._clear_previous_data() 
            self.memory = {} 

    def _load_memory(self):
        if os.path.exists(self.memory_path):
            with open(self.memory_path, "r") as f:
                return json.load(f)
        return {}

    def _clear_previous_data(self):
        """Remove old JSON files."""
        if os.path.exists(self.memory_path):
            os.remove(self.memory_path)
            print(f"🗑️ Deleted old memory file: {self.memory_path}")
        if os.path.exists(self.save_dir):
            for item in os.listdir(self.save_dir):
                item_path = os.path.join(self.save_dir, item)
                # Delete all files and directories except the current version of the JSON file.
                if item_path != self.memory_path: 
                    if os.path.isdir(item_path):
                        shutil.rmtree(item_path)
                    else:
                        os.remove(item_path)
    def save_memory(self, data=None, path=None):
        target_data = data if data is not None else self.memory
        target_path = path if path else self.memory_path
        
        # 1. Sort using the original logic.
        try:
            sorted_data = dict(sorted(target_data.items(), key=lambda x: self._sort_key(x)))
        except Exception as e:
            print(f"⚠️ Sorting failed; saving unsorted data: {e}")
            sorted_data = target_data

        # 2. Atomic write.
        # Create a temporary path, for example data.json -> data.json.tmp.
        tmp_path = f"{target_path}.tmp"

        try:
            # Write to the temporary file.
            with open(tmp_path, "w", encoding='utf-8') as f:
                # ensure_ascii=False preserves Unicode characters instead of emitting \uXXXX escapes.
                json.dump(sorted_data, f, indent=2, ensure_ascii=False)
                
                # === Critical step: force data to disk ===
                # Ensure buffered data is written to disk rather than left in memory.
                f.flush()
                os.fsync(f.fileno())

            # 3. Atomic replacement (Atomic Replace).
            # This is an atomic operation at the operating-system level.
            # Readers see either the old or new version, never an empty or partially written file.
            os.replace(tmp_path, target_path)

        except Exception as e:
            # If writing fails, the original file (target_path) remains intact.
            print(f"❌ [Save Error] Save failed; the original file is unchanged: {e}")
            # Remove the incomplete temporary file.
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _sort_key(self, item):
        # Sorting helper: action_1.
        return int(re.search(r'(\d+)', item[0]).group()) if re.search(r'(\d+)', item[0]) else 0

    def upload(self, img_name, evidence_path, action, preferred_key=None, force_new=False):
        """
        Unified upload interface:
        1. Forced creation -> create a new event.
        2. Try the anchor (preferred_key) -> merge.
        3. Try other events of the same class (global search) -> merge.
        4. No eligible destination -> create a new event.
        
        Returns:
            final_key: The key that receives the data.
            stop_flag: Whether processing stopped because the data already exists.
            tol: The dynamic tolerance of the current event.
            status: Status string.
        """
        logger = get_logger(self.vid_name)
        stop = False
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        curr_frame_idx = get_frame_idx(img_name)
        
        base_action = action.split('_')[0] if "_" in action else action
        
        target_key = None
        status = "" 

        # ==================================================
        # Decision logic.
        # ==================================================

        # --- Priority 1: Force creation ---
        if force_new:
            target_key = None
            status = "NEW_FORCED"
            logger.info(f"⚡️ Force new requested. Ignoring merge check.")

        else:
            # Try merging only when creation is not forced.
            
            # --- Priority 2: Try merging into the anchor ---
            if preferred_key and (preferred_key in self.memory):
                if self._check_tolerance(preferred_key, curr_frame_idx):
                    target_key = preferred_key
                    status = "MERGED_ANCHOR"
            
            # --- Priority 3: Global search ---
            # If the anchor does not match (target_key is None), try other events of the same class.
            if target_key is None:
                # Find all keys of the same class (for example car_1, car_2...).
                candidate_keys = [k for k in self.memory.keys() if k == base_action or k.startswith(f"{base_action}_")]
                
                # Sorting by creation time or numeric suffix may be preferable; iterate directly here.
                for cand_key in candidate_keys:
                    # Skip the anchor that just failed the check.
                    if cand_key == preferred_key: 
                        continue
                    
                    # Check whether the frame can be inserted.
                    if self._check_tolerance(cand_key, curr_frame_idx):
                        target_key = cand_key
                        status = "MERGED_GLOBAL"
                        # logger.info(f"🔍 Global search hit: {curr_frame_idx} -> {cand_key}")
                        break # Stop at the first match.
            
            # --- Priority 4: No match -> mark for creation ---
            if target_key is None:
                if preferred_key:
                    status = "NEW_TOLERANCE" # An anchor exists, but neither it nor another event can accept this frame.
                else:
                    status = "NEW_NO_ANCHOR" # No anchor or other eligible event exists.

        # ==================================================
        # Execute the operation.
        # ==================================================

        # Branch A: Create a new event.
        if target_key is None:
            # Find the next ID.
            used_indices = []
            existing_keys = [k for k in self.memory.keys() if k == base_action or k.startswith(f"{base_action}_")]
            for k in existing_keys:
                if "_" in k:
                    try:
                        idx = int(k.split('_')[-1])
                        used_indices.append(idx)
                    except: pass
            
            next_idx = max(used_indices) + 1 if used_indices else 1
            target_key = f"{base_action}_{next_idx}"
            
            # Initialize.
            self.memory[target_key] = {
                "period": [],
                "generate_time": current_time
            }
            logger.info(f"🆕 [New Event] {target_key} (Reason: {status}) at Frame {curr_frame_idx}")

        # Branch B: Write data (merge / insert).
        if img_name in self.memory[target_key]["period"]:
            stop = True
        else:
            self.memory[target_key]["period"].append(img_name)
            self.memory[target_key]["period"].sort(key=lambda x: get_frame_idx(x))
            self.memory[target_key]["generate_time"] = current_time

        # Save the images.
        if evidence_path and not stop:
            try:
                final_dir = os.path.join(self.save_dir, target_key)
                os.makedirs(final_dir, exist_ok=True)
                final_path = os.path.join(final_dir, os.path.basename(evidence_path))
                if not os.path.exists(final_path):
                    shutil.copy2(evidence_path, final_path)
            except Exception: pass

        self.save_memory()
        
        # Calculate the current tolerance.
        final_len = 0
        if self.memory[target_key]["period"]:
             frames = [get_frame_idx(p) for p in self.memory[target_key]["period"]]
             final_len = max(frames) - min(frames) + 1
        
        return target_key, stop, get_tol(final_len), status

    def _check_tolerance(self, key, curr_frame_idx):
        """Helper: check whether the current frame is within the allowed time range of a key."""
        period_list = self.memory[key]["period"]
        if not period_list:
            return True # Allow insertion into an empty list by default.
            
        frames = [get_frame_idx(p) for p in period_list]
        if not frames: return True
        
        current_len = max(frames) - min(frames) + 1
        TOLERANCE = 5
        
        min_f, max_f = min(frames), max(frames)
        
        # Any frame in [Start - Tol, End + Tol] is considered a match.
        if (min_f - TOLERANCE) <= curr_frame_idx <= (max_f + TOLERANCE):
            return True
        return False