from utils import *
from groundingdino_api import *
from checker import *
import re
import itertools
from logger import get_logger
import traceback
import os
import shutil  # 记得引入 shutil
from datetime import datetime  # <--- 新增引入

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
        """清理旧的 JSON 文件"""
        if os.path.exists(self.memory_path):
            os.remove(self.memory_path)
            print(f"🗑️ Deleted old memory file: {self.memory_path}")
        if os.path.exists(self.save_dir):
            for item in os.listdir(self.save_dir):
                item_path = os.path.join(self.save_dir, item)
                # 删除除了当前版本json以外的所有文件/文件夹
                if item_path != self.memory_path: 
                    if os.path.isdir(item_path):
                        shutil.rmtree(item_path)
                    else:
                        os.remove(item_path)
    def save_memory(self, data=None, path=None):
        target_data = data if data is not None else self.memory
        target_path = path if path else self.memory_path
        
        # 1. 排序 (保留你原有的逻辑)
        try:
            sorted_data = dict(sorted(target_data.items(), key=lambda x: self._sort_key(x)))
        except Exception as e:
            print(f"⚠️ 排序失败，将保存未排序数据: {e}")
            sorted_data = target_data

        # 2. 原子写入逻辑
        # 生成一个临时文件路径，例如 data.json -> data.json.tmp
        tmp_path = f"{target_path}.tmp"

        try:
            # 写入临时文件
            with open(tmp_path, "w", encoding='utf-8') as f:
                # ensure_ascii=False 可以让中文等字符正常显示，而不是 \uXXXX
                json.dump(sorted_data, f, indent=2, ensure_ascii=False)
                
                # === 关键点：强制刷盘 ===
                # 确保数据真的从缓冲区写到了物理硬盘，而不是停在内存里
                f.flush()
                os.fsync(f.fileno())

            # 3. 原子替换 (Atomic Replace)
            # 这一步是操作系统级别的原子操作。
            # 外界看这个文件，要么是旧版本，要么是新版本，绝对看不到“空文件”或“写一半的文件”。
            os.replace(tmp_path, target_path)

        except Exception as e:
            # 如果写入过程中出错，原文件(target_path)完好无损
            print(f"❌ [Save Error] 保存失败，原文件未受影响: {e}")
            # 删掉写坏的临时文件
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _sort_key(self, item):
        # 辅助排序: action_1
        return int(re.search(r'(\d+)', item[0]).group()) if re.search(r'(\d+)', item[0]) else 0

    def upload(self, img_name, evidence_path, action, preferred_key=None, force_new=False):
        """
        统一上传接口：
        1. 强制新建 -> 新建
        2. 尝试合并到锚点 (preferred_key) -> 合并
        3. 尝试合并到同类其他事件 (Global Search) -> 合并
        4. 无处可去 -> 新建
        
        Returns:
            final_key: 实际写入的 Key
            stop_flag: 是否因为已存在而停止
            tol: 当前事件的动态容差
            status: 状态字符串
        """
        logger = get_logger(self.vid_name)
        stop = False
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        curr_frame_idx = get_frame_idx(img_name)
        
        base_action = action.split('_')[0] if "_" in action else action
        
        target_key = None
        status = "" 

        # ==================================================
        # 决策逻辑
        # ==================================================

        # --- Priority 1: 强制新建 ---
        if force_new:
            target_key = None
            status = "NEW_FORCED"
            logger.info(f"⚡️ Force new requested. Ignoring merge check.")

        else:
            # 只有非强制新建时，才尝试合并逻辑
            
            # --- Priority 2: 尝试合并到锚点 (Anchor) ---
            if preferred_key and (preferred_key in self.memory):
                if self._check_tolerance(preferred_key, curr_frame_idx):
                    target_key = preferred_key
                    status = "MERGED_ANCHOR"
            
            # --- Priority 3: 全局搜索 (Global Search) ---
            # 如果锚点没接上 (target_key is None)，尝试找如同类别的其他事件
            if target_key is None:
                # 找出所有同类 key (例如 car_1, car_2...)
                candidate_keys = [k for k in self.memory.keys() if k == base_action or k.startswith(f"{base_action}_")]
                
                # 按创建时间或数字后缀排序可能更好，这里简单遍历
                for cand_key in candidate_keys:
                    # 跳过刚刚检查失败的锚点
                    if cand_key == preferred_key: 
                        continue
                    
                    # 检查是否能塞进去
                    if self._check_tolerance(cand_key, curr_frame_idx):
                        target_key = cand_key
                        status = "MERGED_GLOBAL"
                        # logger.info(f"🔍 Global search hit: {curr_frame_idx} -> {cand_key}")
                        break # 找到一个就停止
            
            # --- Priority 4: 实在接不上 -> 标记为需要新建 ---
            if target_key is None:
                if preferred_key:
                    status = "NEW_TOLERANCE" # 有锚点但接不上，且也没别的地方去
                else:
                    status = "NEW_NO_ANCHOR" # 本来就没锚点，也没别的地方去

        # ==================================================
        # 执行操作
        # ==================================================

        # 分支 A: 执行新建
        if target_key is None:
            # 找 ID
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
            
            # 初始化
            self.memory[target_key] = {
                "period": [],
                "generate_time": current_time
            }
            logger.info(f"🆕 [New Event] {target_key} (Reason: {status}) at Frame {curr_frame_idx}")

        # 分支 B: 执行写入 (Merge / Insert)
        if img_name in self.memory[target_key]["period"]:
            stop = True
        else:
            self.memory[target_key]["period"].append(img_name)
            self.memory[target_key]["period"].sort(key=lambda x: get_frame_idx(x))
            self.memory[target_key]["generate_time"] = current_time

        # 保存图片
        if evidence_path and not stop:
            try:
                final_dir = os.path.join(self.save_dir, target_key)
                os.makedirs(final_dir, exist_ok=True)
                final_path = os.path.join(final_dir, os.path.basename(evidence_path))
                if not os.path.exists(final_path):
                    shutil.copy2(evidence_path, final_path)
            except Exception: pass

        self.save_memory()
        
        # 计算当前的 Tol
        final_len = 0
        if self.memory[target_key]["period"]:
             frames = [get_frame_idx(p) for p in self.memory[target_key]["period"]]
             final_len = max(frames) - min(frames) + 1
        
        return target_key, stop, get_tol(final_len), status

    def _check_tolerance(self, key, curr_frame_idx):
        """辅助函数：检查当前帧是否在某个 Key 的允许时间范围内"""
        period_list = self.memory[key]["period"]
        if not period_list:
            return True # 空列表默认允许插入
            
        frames = [get_frame_idx(p) for p in period_list]
        if not frames: return True
        
        current_len = max(frames) - min(frames) + 1
        TOLERANCE = 5
        
        min_f, max_f = min(frames), max(frames)
        
        # 只要在 [Start - Tol, End + Tol] 范围内，就算匹配
        if (min_f - TOLERANCE) <= curr_frame_idx <= (max_f + TOLERANCE):
            return True
        return False