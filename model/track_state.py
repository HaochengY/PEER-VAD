import os
import math

class TrackState:
    """
    状态胶囊：多路赛马版。
    维护多个潜在的身份序列，谁先积攒够 patience 数量，谁就篡位成为新的 Anchor。
    """
    def __init__(self, action, patience=10, max_queues=20, memory_manager=None):
        self.anchor_path = None      # 当前的老皇上
        self.candidates = []         # 挑战者列表：[ [path1, path2], [pathA], ... ]
        self.max_queues = max_queues # 最大同时容纳的队伍数（用户设定 20）
        self.action = action
        self.memory_manager = memory_manager

    @property
    def is_tracking(self):
        return self.anchor_path is not None
    @property
    def patience(self):
        """
        动态计算耐心值：
        策略：Patience 正比于 sqrt(Current_Length)
        约束：
          1. Min = 1 (Length=1时)
          2. Max = 10
        """
        # 1. 获取当前序列长度
        _, current_len = self.get_anchor_info()
        
        # 如果没有找到记录（刚开始），长度视为 1
        if current_len < 1:
            return 1
            
        # 2. 计算公式：P = sqrt(L)
        # 您可以微调系数，比如 1.2 * sqrt(L) 让它涨得稍微快一点点
        raw_patience = math.sqrt(current_len)
        
        # 3. 取整并应用上下限
        # int(3.9) -> 3, round(3.9) -> 4。这里推荐 round 更加平滑
        val = int(round(raw_patience))
        
        # 4. 强制约束范围 [1, 10]
        return max(2, min(val, 10))
    
    def initialize(self, path):
        """初始化老皇上"""
        if path and os.path.exists(path):
            self.anchor_path = path
            self.candidates = []

    def confirm_match(self):
        """当前帧匹配老皇上成功 -> 杀掉所有挑战者，皇位稳固"""
        self.candidates = []

    def contains(self, path):
        """检查该路径是否存在于【任何一个】候选队列中"""
        # 1. 检查是否是老皇上
        if self.anchor_path == path:
            return True
            
        # 2. 检查是否在任何候选挑战者队伍里
        for queue in self.candidates:
            if path in queue:
                return True
        return False
    
    def get_candidate_heads(self):
        """
        获取所有候选队列的【队尾】图片（用来做比对）。
        Returns: list of (index, image_path)
        """
        return [(i, queue[-1]) for i, queue in enumerate(self.candidates)]
    
    def get_anchor_info(self):
        """
        查找当前 anchor_path 归属于 MemoryManager 中的哪个 Key。
        
        Returns:
            tuple: (key, length) 
                   - key: 所在的事件ID (如 'car_1')，没找到则为 None
                   - length: 该事件当前包含的帧数 (period长度)，没找到则为 0
        """
        # 1. 安全检查：如果没有 anchor 或 memory_manager 未连接
        if not self.anchor_path or not self.memory_manager:
            return None, 0

        # 2. 预处理：提取 anchor 的纯文件名 (以防 memory 里存的是文件名而 anchor 是全路径)
        import os
        anchor_basename = os.path.basename(self.anchor_path)

        # 3. 遍历 Memory 查找
        # self.memory_manager.memory 结构: { "car_1": {"period": [...], ...}, ... }
        for key, data in self.memory_manager.memory.items():
            period_list = data.get("period", [])
            
            # --- 匹配逻辑 ---
            # 情况 A: Memory 里存的就是全路径，直接从 list 查找 (最快)
            if self.anchor_path in period_list:
                return key, len(period_list)
            
            # 情况 B: Memory 里存的是文件名，需要比对 basename (稍慢但稳健)
            # 只有当 period_list 不为空时才检查，避免空循环
            if period_list:
                # 检查列表里的最后一个（最新）或者第一个，通常 anchor 都在末尾附近
                # 或者粗暴一点：直接看有没有文件名匹配的
                # 为了性能，我们可以先检查最后一个元素是否匹配，不匹配再遍历
                if os.path.basename(period_list[-1]) == anchor_basename:
                    return key, len(period_list)
                
                # 全遍历检查
                for item in period_list:
                    if os.path.basename(item) == anchor_basename:
                        self.anchor_length = len(period_list)
                        return key, len(period_list)

        # 4. 找了一圈没找到
        self.anchor_length = 0
        return None, 0
    
    def append_to_candidate(self, idx, path):
        """
        [匹配挑战者成功]：给第 idx 号队伍加一分
        Returns: 
            - List[str]: 如果胜出，返回包含所有兄弟的列表 [brother1, brother2, ..., current]
            - None: 如果还在积攒中
        """
        if idx < 0 or idx >= len(self.candidates):
            return None

        self.candidates[idx].append(path)
        
        # 👑 检查是否篡位成功
        if len(self.candidates[idx]) >= self.patience:
            # 胜出！保存整个列表（深拷贝一份，防止被 clear 影响）
            winners = list(self.candidates[idx])
            
            # 最后一帧成为新皇上
            self.anchor_path = winners[-1]
            self.candidates = [] # 清空其他失败者
            
            return winners # <--- 🔥 返回赢家列表
        
        return None

    def create_new_candidate(self, path):
        """
        [没人认领]：自立门户，创建一个新队伍
        """
        # 如果队伍满了，为了内存安全，删掉最老的一个队伍（或者最早没更新的）
        if len(self.candidates) >= self.max_queues:
            self.candidates.pop(0) 
            
        self.candidates.append([path])

    def clear_all(self):
        self.candidates = []
