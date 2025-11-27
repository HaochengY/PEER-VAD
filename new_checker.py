import json
import glob
import os
from datetime import datetime
from logger import get_logger
from PIL import Image

# 假设引用
from qwen_api import *
# from utils import save_bbox_crop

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
    def __init__(self, vid_name, model, tokenizer, processor, stats):
        self.vid_name = vid_name
        self.logger = get_logger(vid_name)
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.stats = stats

        # 策略配置：将不同类别的检测参数提取出来
        self.strategies = {
            'bicycle': {'qs': ['Is the person in this image riding a bicycle?'], 
                        'th': 0.7},
            'segway':  {'qs': ['Is the person riding a segway?', 'Is the person riding a unicycle?'], 
                        'th': 0.6},
            'cart':       {'qs': ['Is the person walking with a trolley or cart?'], 
                           'th': 0.6},
            # Posture 比较特殊，单独处理逻辑，这里仅作参考
            'posture':    {'qs': [f"Is the person {act}?" for act in ['fighting', 'jumping', 'kicking', 'falling', 'squatting']], 
                           'th': 0.6},
            'skateboard': {'qs': ['Is the person skateboarding? Check strictly for a board with wheels.'], 'th': 0.7}
        }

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
        """处理人脸相似度，包含独立的缓存逻辑"""
        base_dir = os.path.dirname(os.path.dirname(img1_path))
        cache_path = os.path.join(base_dir, "similarity_cache.json")
        
        img1_name = os.path.splitext(os.path.basename(img1_path))[0]
        img2_name = os.path.splitext(os.path.basename(img2_path))[0]
        key = f"{img1_name}_vs_{img2_name}.jpg"

        # 使用上下文管理器处理相似度缓存，确保读写安全
        with PersistentCache(cache_path, self.logger) as cache:
            cached_sim = cache.get(key, 'similarity')
            if cached_sim is not None:
                return cached_sim
            
            # ... 这里执行你的图片拼接和 VQA 调用逻辑 ...
            # 模拟调用
            # question = "Same person?"
            # similarity = self._call_vqa(merged_img_path, question)
            similarity = 0.5 # 占位符
            
            cache.set(key, 'similarity', similarity)
            cache.set(key, 'path', "path/to/saved/concat.jpg")
            return similarity

    def detect_single_crop(self, img_path, check_type, prev_evidence, cache_manager):
        """
        处理单张图片的检测逻辑
        Returns: (final_score, raw_score)
        """
        # 1. 尝试从缓存读取 raw_score
        raw_score = cache_manager.get(img_path, check_type)
        is_cached = raw_score is not None

        # 2. 如果没有缓存，执行 VQA
        if not is_cached:
            if check_type in self.strategies:
                cfg = self.strategies[check_type]
                max_conf = 0.0
                # 遍历问题列表 (针对 segway 这种多问题的情况)
                for q in cfg['qs']:
                    conf = self._call_vqa(img_path, q)
                    if conf > max_conf:
                        max_conf = conf
                    # 剪枝优化：如果已经超过阈值，就不问下一个问题了
                    if max_conf > cfg['th']:
                        break
                raw_score = max_conf
            else:
                self.logger.warning(f"Unknown check_type: {check_type}")
                raw_score = 0.0
            
            # 写入缓存 (Batch write 会在 exit 时触发)
            cache_manager.set(img_path, check_type, raw_score)
            if not is_cached:
                self.logger.info(f"计算新分数: {img_path} [{check_type}] = {raw_score:.4f}")
        else:
            self.logger.info(f"命中缓存: {img_path} [{check_type}] = {raw_score:.4f}")

        # 3. 后处理逻辑 (相似度过滤)
        # 这一步的计算结果不存入 JSON，只影响本次返回
        final_score = raw_score
        
        # 需要相似度检查的类型
        needs_reid = check_type in ['skateboard', 'posture'] 
        
        if needs_reid and prev_evidence and final_score > 0:
            sim = self._compare_faces(img_path, prev_evidence)
            if sim < 0.6:
                self.logger.info(f"相似度过低 ({sim:.2f})，丢弃结果。")
                final_score = 0.0

        return final_score, raw_score

    def process_frame(self, frame_evidence_dir, img_name, check_type="skateboard", prev_evidence=None):
        """
        主入口：处理某一帧的所有 Crops
        """
        evidence_list = sorted(glob.glob(os.path.join(frame_evidence_dir, f"{img_name}_[0-9]*.jpg")))
        if not evidence_list:
            return False, prev_evidence, 0

        self.logger.info(f"[{check_type}] Processing {len(evidence_list)} crops for {img_name}")
        
        scores = {}
        
        # 路径处理
        json_path = os.path.join(frame_evidence_dir, 'anomaly_cache.json').replace("cache/", "")
        
        # 🔥 性能优化核心：使用 with 语句块
        # 在这个块结束前，所有的 set 操作都在内存中，最后只进行一次磁盘 IO
        with PersistentCache(json_path, self.logger) as cache_mgr:
            for evidence_path in evidence_list:
                final_score, _ = self.detect_single_crop(
                    evidence_path, 
                    check_type, 
                    prev_evidence, 
                    cache_mgr
                )
                scores[evidence_path] = final_score

        # 4. 选出最佳结果
        threshold = self.strategies.get(check_type, {}).get('th', 0.7)
        valid_scores = {p: s for p, s in scores.items() if s >= threshold}

        if not valid_scores:
            self.logger.info(f"❌ No valid evidence for {img_name}")
            return False, prev_evidence, 0

        best_path = max(valid_scores, key=valid_scores.get)
        best_score = valid_scores[best_path]
        
        self.logger.info(f"🏆 Best evidence: {os.path.basename(best_path)} (Score: {best_score:.4f})")
        
        return True, best_path, best_score