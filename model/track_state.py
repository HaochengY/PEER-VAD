import os
import math

def get_frame_idx(path):
    """
    解析路径中的帧号。
    针对格式: .../339_2_dino_people.jpg -> 解析出 339
    """
    try:
        if not path:
            return -1
            
        # 1. 获取文件名: '339_2_dino_people.jpg'
        filename = path.split('/')[-1]
        
        # 2. 去除后缀: '339_2_dino_people'
        name_no_ext = filename.split('.')[0]
        
        # 3. 按下划线分割并取第一个元素: ['339', '2', 'dino', 'people'] -> '339'
        # 注意：这里改成了 [0]
        frame_str = name_no_ext.split('_')[0]
        
        return int(frame_str)
    except Exception as e:
        # print(f"解析帧号失败: {path}, {e}")
        return -1

class TrackState:
    """
    状态胶囊：多路赛马版。
    维护多个潜在的身份序列，支持基于时间跨度的自动过期清理 (TTL)。
    """
    def __init__(self, action, patience=10, max_queues=20, max_gap=30, memory_manager=None):
        self.anchor_path = None      
        self.candidates = []         
        self.max_queues = max_queues 
        self.action = action
        self.memory_manager = memory_manager
        
        # 新增：最大允许的时间断档（帧数）
        # 如果当前帧 - 候选队列最后一帧 > max_gap，则视为该候选已过期
        self.max_gap = max_gap 

    @property
    def is_tracking(self):
        return self.anchor_path is not None

    @property
    def patience(self):
        """动态计算耐心值 (保持不变)"""
        _, current_len = self.get_anchor_info()
        if current_len < 1: return 1
        raw_patience = math.sqrt(current_len)
        val = int(round(raw_patience))
        return max(2, min(val, 10))
    
    def initialize(self, path):
        if path and os.path.exists(path):
            self.anchor_path = path
            self.candidates = []

    def confirm_match(self):
        self.candidates = []

    def contains(self, path):
        if self.anchor_path == path:
            return True
        for queue in self.candidates:
            if path in queue:
                return True
        return False
    
    def get_candidate_heads(self):
        return [(i, queue[-1]) for i, queue in enumerate(self.candidates)]
    
    def get_anchor_info(self):
        # (保持原逻辑不变，省略以节省篇幅)
        if not self.anchor_path or not self.memory_manager:
            return None, 0
        anchor_basename = os.path.basename(self.anchor_path)
        for key, data in self.memory_manager.memory.items():
            period_list = data.get("period", [])
            if self.anchor_path in period_list:
                return key, len(period_list)
            if period_list and os.path.basename(period_list[-1]) == anchor_basename:
                return key, len(period_list)
        return None, 0

    # =========================================================
    # 🔥 核心修改：追加时的过期检查
    # =========================================================
    def append_to_candidate(self, idx, path):
        """
        [匹配挑战者成功]
        在追加之前，先检查时间跨度。如果跨度太大，说明是误匹配了“僵尸”候选，
        应该拒绝匹配并清理该候选。
        """
        if idx < 0 or idx >= len(self.candidates):
            return None

        current_frame = get_frame_idx(path)
        last_frame_path = self.candidates[idx][-1]
        last_frame = get_frame_idx(last_frame_path)

        # 1. 计算时间差
        gap = current_frame - last_frame

        # 2. 检查是否超时 (TTL Check)
        # gap > 1 是为了容错，防止解析失败导致 gap 异常
        # gap > self.max_gap 说明断档太久了
        if 1 < gap > self.max_gap:
            # print(f"⚠️ [过期清理] 候选队列 {idx} (Last: {last_frame}) 距离当前 {current_frame} 太远 (Gap: {gap})，已移除。")
            
            # 这是一个“僵尸”队列，虽然视觉匹配了，但时间逻辑不通
            # 我们直接删除这个队列，并返回 None (表示匹配失败)
            # 这样外部逻辑会 fallback 到 create_new_candidate
            self.candidates.pop(idx)
            return None

        # 3. 正常追加
        self.candidates[idx].append(path)
        
        # 👑 检查是否篡位成功
        if len(self.candidates[idx]) >= self.patience:
            winners = list(self.candidates[idx])
            self.anchor_path = winners[-1]
            self.candidates = [] 
            return winners 
        
        return None

    # =========================================================
    # 🔥 核心修改：新建/维护时的批量清理
    # =========================================================
    def clean_stale_candidates(self, current_path):
        """
        根据当前帧，清理所有已经过期的候选队伍。
        建议在每一帧处理开始时，或者 create_new_candidate 时调用。
        """
        current_frame = get_frame_idx(current_path)
        if current_frame == -1: return

        # 保留那些 "当前帧 - 队尾帧 <= max_gap" 的队伍
        # 也就是说，剔除掉那些 "差距 > max_gap" 的队伍
        valid_candidates = []
        for queue in self.candidates:
            if not queue: continue
            last_frame = get_frame_idx(queue[-1])
            
            # 如果解析失败或者 gap 在允许范围内，保留
            if last_frame == -1 or (current_frame - last_frame <= self.max_gap):
                valid_candidates.append(queue)
            else:
                pass 
                print(f"🧹 [清理] 移除过期候选 (Last: {last_frame}, Curr: {current_frame})")
        
        self.candidates = valid_candidates

    def create_new_candidate(self, path):
        """
        [没人认领]：自立门户
        在此之前，先顺手清理一下内存里的僵尸候选
        """
        # 1. 先根据当前时间清理一波过期的
        self.clean_stale_candidates(path)

        # 2. 正常的 Max Queues 限制 (如果清理后还是满的，踢掉最旧的)
        if len(self.candidates) >= self.max_queues:
            self.candidates.pop(0) 
            
        self.candidates.append([path])

    def clear_all(self):
        self.candidates = []