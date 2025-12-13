import json
import glob
import os
from datetime import datetime
from logger import get_logger
from PIL import Image

# 假设引用
from qwen_api import *
from model.track_state import TrackState

class PersistentCache:
    """
    I/O 优化核心：上下文管理器。
    进入时读取 JSON，退出时如果数据有变动则自动保存。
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
        # 只有当数据被标记为修改，且没有发生异常时才保存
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
        """设置值并标记为已修改"""
        if key not in self.data:
            self.data[key] = {}
        
        # 只有值真的改变了才标记 modified，减少无效 IO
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

        # 策略配置：将不同类别的检测参数提取出来
        self.strategies = {
            'bicycle': {'qs': ['Is the person in this image riding a bicycle?'], 
                        'th': 0.7},
            'segway':  {'qs': ['Is the person riding a segway?', 'Is the person riding a unicycle?'], 
                        'th': 0.6},
            'cart':       {'qs': ['Is the person in this image walking with a trolley or cart?'], 
                           'th': 0.6},
            # Posture 比较特殊，单独处理逻辑，这里仅作参考
            'posture':    {'qs': [f"Is the person in this image {act}?" for act in ['fighting', 'jumping', 'kicking', 'falling', 'squatting']], 
                           'th': 0.6},
            'skateboard': {'qs': ['Is the person skateboarding? Check strictly for a board with wheels.'], 'th': 0.6},
            'vehicle': {'qs': ['Is there a vehicle?'], 'th': 0.65},
            'motorcycle': {'qs': ['Is there a motorcycle?'], 'th': 0.65},

       
        }

    def get_cached_result(self, frame_name, action):
        """
        尝试获取缓存结果。
        如果 frame_name 不存在，或者 action 不存在，返回 None。
        """
        # 使用 get(key, {}) 安全访问，防止 KeyError
        return self.results_cache.get(frame_name, {}).get(action, None)

    def cache_result(self, frame_name, action, result):
        """
        以嵌套结构保存结果。
        """
        # 1. 确保 frame 层级的字典存在
        if frame_name not in self.results_cache:
            self.results_cache[frame_name] = {}
            
        # 2. 存入 action 对应的结果
        self.results_cache[frame_name][action] = result



    def _call_vqa(self, img_path, question):
        """底层模型调用封装"""
        # 这里调用你的 yes_no_probability_and_answer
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
        处理人脸相似度，包含独立的缓存逻辑。
        将两张图片统一 resize 到 (512,512) 后拼接，调用 VQA 判断。
        """
        # 1. 基础路径准备
        # 假设 img1_path 是 .../crop/01_0055/face_1.jpg -> base_dir 是 .../crop/01_0055
        base_dir = os.path.dirname(os.path.dirname(img1_path))
        cache_path = os.path.join(base_dir, "similarity_cache.json")
        similarity_dir = os.path.join(base_dir, "similarity")
        
        img1_name = os.path.splitext(os.path.basename(img1_path))[0]
        img2_name = os.path.splitext(os.path.basename(img2_path))[0]
        key = f"{img1_name}_vs_{img2_name}.jpg"

        # 2. 使用上下文管理器处理缓存
        with PersistentCache(cache_path, self.logger) as cache:
            # --- 尝试读取缓存 ---
            cached_sim = cache.get(key, 'similarity')
            
            if cached_sim is not None:
                cached_path = cache.get(key, 'path')
                self.logger.info(f"[compare faces] ⚡️ 缓存命中: {cached_path} 相似度: {cached_sim}")
                return cached_path, cached_sim
            
            # --- 缓存未命中，执行计算逻辑 ---
            target_path = os.path.join(similarity_dir, key)
            
            # 确保保存目录存在
            os.makedirs(similarity_dir, exist_ok=True)
            
            # (1) 图片处理：Resize + Concat
            try:
                resize_to = (512, 512)
                img1 = Image.open(img1_path).convert("RGB").resize(resize_to)
                img2 = Image.open(img2_path).convert("RGB").resize(resize_to)
                
                w, h = resize_to
                concat = Image.new("RGB", (w * 2, h))
                concat.paste(img1, (0, 0))
                concat.paste(img2, (w, 0))
                
                # 保存拼接图
                concat.save(target_path)
            except Exception as e:
                self.logger.error(f"❌ 图片处理失败: {e}")
                return None, 0.0

            # (2) 调用大模型
            q = "Please carefully compare whether these two people depict the **same person**. According to the color of their shirt or pants."
            similarity = self._call_vqa(target_path, q)
            self.logger.info(f"[compare faces] 🆕 计算完成: {target_path} 相似度: {similarity:.3f}")

            # (3) 写入缓存 (注意：PersistentCache 不支持下标赋值，使用 set)
            cache.set(key, 'similarity', similarity)
            cache.set(key, 'path', target_path)
            cache.set(key, 'generated_time', str(datetime.now()))
            
            return target_path, similarity

    def _verify_identity(self, dataset, curr_img_path, state: TrackState):
        """
        身份验证：多路赛马机制 (带全局查重)
        """
        # 1. 初始化
        if not state.is_tracking:
            self.logger.info(f"🆕 [ReID] 初始化身份锚点: {os.path.basename(curr_img_path)}")
            state.initialize(curr_img_path)
            return [curr_img_path]

        # === 🔥 全局防重判断 ===
        # 如果这张图已经在 State 里了（无论是作为 Anchor 还是 Candidate），
        # 都不需要再处理了。
        # 注意：如果它在 Candidate 里，返回 False，因为它还没胜出，对外界来说还不算 ReID 成功。
        if state.contains(curr_img_path):
            # self.logger.info(f"   -> 🛑 路径已存在于状态中，跳过重复处理。")
            
            # 特殊情况：如果它恰好就是 Anchor，那应该返回 True
            if curr_img_path == state.anchor_path:
                return [curr_img_path]
            
            # 如果它只是 Candidate 中的一员，说明还在观察期，返回 False
            return None

        # 2. 优先匹配【老皇上 (Anchor)】
        _, sim_main = self._compare_faces(curr_img_path, state.anchor_path)
        
        SIM_TH_MAIN = 0.6     
        SIM_TH_CANDIDATE = 0.5 


        if sim_main >= SIM_TH_MAIN:
            self.logger.info(f"✅ [ReID] 身份匹配 (Sim: {sim_main:.2f})")
            state.confirm_match() # 清空所有候选队
            state.anchor_path = curr_img_path # 更新锚点
            return [curr_img_path]

        # 3. 匹配失败，进入【多路赛马】环节
        # self.logger.info(f"⚠️ [ReID] 与锚点不符 (Sim: {sim_main:.2f})，进入赛马模式...")
        if dataset == 'shanghaitech':
            heads = state.get_candidate_heads() 
            
            best_idx = -1
            best_sim = -1.0

            for idx, head_path in heads:
                # 这里不需要再判断 head_path == curr_img_path 了，因为最上面的 state.contains 已经拦住了
                _, sim = self._compare_faces(curr_img_path, head_path)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

            # A. 找到了亲兄弟 (加入现有队伍)
            if best_idx != -1 and best_sim >= SIM_TH_CANDIDATE:
                
                self.logger.info(f"   -> 🔗 加入候选队 #{best_idx} (Sim: {best_sim:.2f})")
                
                winning_list = state.append_to_candidate(best_idx, curr_img_path)
                
                if winning_list:
                    self.logger.warning(f"👑 [ReID] 候选队 #{best_idx} 胜出！一次性找回 {len(winning_list)} 帧！")
                    self.logger.warning(winning_list)

                    state.anchor_path = winning_list[-1] # 更新锚点
                    
                    return winning_list # 🔥 返回捞回来的所有兄弟！
                else:
                    return None

            # B. 谁都不像 (自立门户)
            else:
                self.logger.info(f"   -> 🚩 谁都不像 (Max Sim: {best_sim:.2f})，自立门户。")
                state.create_new_candidate(curr_img_path)
                return None
        else:
            return None
        
    def detect_single_crop(self, img_path, check_type, cache_manager):
        """
        【简化版】只负责计算/读取 VQA 分数，不处理 prev_evidence
        """
        # 1. 读缓存
        raw_score = cache_manager.get(img_path, check_type)
        if raw_score is not None:
            return raw_score

        # 2. 计算分数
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
        
        # 3. 写缓存
        cache_manager.set(img_path, check_type, raw_score)
        # self.logger.info(f"计算新分数: {os.path.basename(img_path)} = {raw_score:.4f}")
        
        return raw_score
    
    
    def process_frame(self, dataset, frame_evidence_dir, img_name, check_type, state: TrackState, 
                      grounding_prompt, check_optical, check_yolo):
        """
        主入口：
        支持多重检测逻辑（例如：先查 Segway，没查到再查 Posture）
        
        Returns:
            found (bool): 是否成功
            state (TrackState): 更新后的状态
            evidence (list): 证据图片列表
            score (float): 分数
            detected_type (str): 最终锁定的动作类型 (例如输入posture，但实际检测到了segway)
        """
        # =======================================================
        # 1. 准备证据列表 (Evidence Preparation)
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
        # ❌ 早期返回：补充第5个返回值 (默认返回请求的 check_type)
        if not evidence_list:
            return False, state, None, 0.0, check_type
        else:
            if dataset == 'Ped2' and grounding_prompt == 'bicycle':
                return True, state, evidence_list[0], 0.7, check_type

        # =======================================================
        # 2. 构建检测队列
        # =======================================================
        if check_optical and check_type == 'posture':
            check_queue = ['segway', "motorcycle", 'posture']
        else:
            check_queue = [check_type]
        
        if check_type == 'skateboard':
            check_queue = ['motorcycle', 'skateboard']

        self.logger.info(f"Processing Order: {check_queue} | Total Images: {len(evidence_list)}")

        global_max_score = 0.0
        # 用来记录最高分是在哪个类型下跑出来的（用于失败时的返回）
        type_for_max_score = check_type 
        
        # =======================================================
        # 3. 循环执行检测
        # =======================================================
        json_path = os.path.join(frame_evidence_dir, 'anomaly_cache_2.json').replace("cache/", "")

        with PersistentCache(json_path, self.logger) as cache_mgr:
            
            for current_type in check_queue:
                # --- A. 海选 ---
                candidates = [] 
                threshold = self.strategies.get(current_type, {}).get('th', 0.7)

                for evidence_path in evidence_list:
                    score = self.detect_single_crop(evidence_path, current_type, cache_mgr)
                    
                    # 记录全局最高分及其对应的类型
                    if score > global_max_score:
                        global_max_score = score
                        type_for_max_score = current_type # 记录下最高分是由谁产生的
                    self.logger.info(f"   -> [{current_type}] Hit: {os.path.basename(evidence_path)} Score: {score:.4f}")
                        
                    if score >= threshold:
                        candidates.append((evidence_path, score))

                if not candidates:
                    continue

                # --- B. 排序 ---
                candidates.sort(key=lambda x: x[1], reverse=True)

                # --- C. 精选 (ReID) ---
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

                # --- D. 成功判定 ---
                if found_target:
                    self.logger.info(f"🏆 Detected [{current_type}]: {os.path.basename(best_path)} (Score: {best_score:.4f})")
                    
                    # ✅ 修改点：返回第5个参数 current_type
                    # 告诉外界：我实际上检测到了 'segway'
                    return True, state, found_evidence_list, best_score, current_type

        # =======================================================
        # 4. 最终兜底
        # =======================================================
        self.logger.info(f"❌ Nothing found in {check_queue}. Max Score was: {global_max_score:.4f} (from {type_for_max_score})")
        
        # ✅ 修改点：即使失败，也返回是哪个类型跑出了这个最高分
        # (或者你可以简单地返回原始 check_type，看业务需求)
        return False, state, None, global_max_score, type_for_max_score