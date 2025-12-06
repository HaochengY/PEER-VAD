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
    
    def upload(self, img_name, evidence_path, action, force_new=False, manual_key=None):
        """
        基于时间连续性的记忆上传逻辑。
        
        Args:
            img_name: 大图路径 (包含帧号)
            evidence_path: Crop图片路径
            action: 动作名称
            force_new: 是否强制新建 (当 manual_key 为 None 时生效)
            manual_key: 强制指定写入的事件 Key (用于批量写入时锁定目标)
        
        Returns:
            current_key, memory, stop_flag, tol
        """
        logger = get_logger(self.vid_name)
        stop = False
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 0. 解析帧号
        curr_frame_idx = get_frame_idx(img_name)
        if curr_frame_idx == -1:
            logger.error(f"❌ 无法解析帧号: {img_name}")
            return action, self.memory, True, 5

        # 1. 确定基础动作类型 (去除后缀，如 car_1 -> car)
        base_action = action.split('_')[0] if "_" in action else action
        
        target_key = None
        candidates = []
        
        # ==================================================
        # 2. 确定 Target Key (优先级: Manual > Force > Auto)
        # ==================================================
        
        if manual_key:
            # 【A】指定模式：直接锁定目标，忽略搜索
            target_key = manual_key
            # 防御性代码：如果 Key 不存在则初始化
            if target_key not in self.memory:
                self.memory[target_key] = {
                    "period": [], 
                    "generate_time": current_time
                }
        
        elif force_new:
            # 【B】强制新建模式：显式置空，触发下方新建逻辑
            logger.info(f"⚡️ [强制新建] Frame {curr_frame_idx} 收到 force_new 指令。")
            target_key = None 
            
        else:
            # 【C】自动搜索模式：基于时间连续性 (Range Matching)
            existing_keys = [k for k in self.memory.keys() if k == base_action or k.startswith(f"{base_action}_")]
            TOLERANCE = 5 
            
            for key in existing_keys:
                period_list = self.memory[key]["period"]
                if not period_list: continue
                
                # 获取该事件的时间范围
                start_frame = get_frame_idx(period_list[0])
                end_frame = get_frame_idx(period_list[-1])
                
                # 判断当前帧是否在 [Start-Tol, End+Tol] 范围内
                if (start_frame - TOLERANCE) <= curr_frame_idx <= (end_frame + TOLERANCE):
                    midpoint = (start_frame + end_frame) / 2
                    distance = abs(midpoint - curr_frame_idx)
                    candidates.append((distance, key))
                    
            # 循环结束后，从所有匹配的候选者中，选择距离最小的一个
            if candidates:
                # 按照距离 (index 0) 排序
                candidates.sort(key=lambda x: x[0])
                
                # 选取最近的 key
                target_key = candidates[0][1]

        # ==================================================
        # 3. 执行：归入 (Merge) OR 新建 (Create)
        # ==================================================
        if target_key:
            # --- 分支 A: 准备归入 target_key ---
            
            # 【核心修改】全局去重检查
            # 即使我们要加到 target_key，也要先检查这张图是不是已经在 *任何* 同类事件里了
            already_exists_anywhere = False
            
            # 找出所有同系 key (例如 posture_1, posture_2...)
            all_related_keys = [k for k in self.memory.keys() if k == base_action or k.startswith(f"{base_action}_")]
            
            for k in all_related_keys:
                if img_name in self.memory[k]["period"]:
                    already_exists_anywhere = True
                    # 如果需要调试，可以取消注释下面这行
                    # logger.info(f"Frame {curr_frame_idx} 已存在于 {k} 中，跳过。")
                    break
            
            if not already_exists_anywhere:
                # 只有全局都不存在，才加入
                self.memory[target_key]["period"].append(img_name)
                # 重新排序 (按帧号)
                self.memory[target_key]["period"].sort(key=lambda x: get_frame_idx(x))
                self.memory[target_key]["generate_time"] = current_time
                
                # 非手动模式下打印日志
                if not manual_key:
                    logger.info(f"🔗 [合并] Frame {curr_frame_idx} 归入现有事件 {target_key}")
            else:
                # 如果已存在于任何地方，标记 Stop
                stop = True

        else:
            # --- 分支 B: 创建新事件 ---
            
            # 计算下一个可用的 ID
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
            
            # 初始化新事件
            self.memory[target_key] = {
                "period": [img_name],
                "generate_time": current_time
            }
            logger.info(f"🆕 [新建事件] Frame {curr_frame_idx} 创建新事件 {target_key}")

        current_key = target_key

        # 4. 保存证据图片 (Crop)
        if evidence_path and not stop: # 如果 stop=True (已存在)，通常也不需要覆盖保存图片
            try:
                final_dir = os.path.join(self.save_dir, current_key)
                os.makedirs(final_dir, exist_ok=True)
                final_path = os.path.join(final_dir, os.path.basename(evidence_path))
                
                if not os.path.exists(final_path):
                    shutil.copy2(evidence_path, final_path)
            except Exception as e:
                logger.error(f"Failed to copy evidence: {e}")

        # 5. 写入磁盘 (保存 Memory JSON)
        self.save_memory()
        
        # 6. 计算动态 Tolerance
        tol = 5 # 默认值
        if current_key in self.memory:
            paths = self.memory[current_key]["period"]
            if paths:
                try:
                    # 使用 max - min 计算跨度
                    frame_nums = [get_frame_idx(p) for p in paths]
                    if frame_nums:
                        length = max(frame_nums) - min(frame_nums) + 1
                        tol = get_tol(length) # 假设 get_tol 是外部函数
                except Exception as e:
                    pass
        
        return current_key, self.memory, stop, tol