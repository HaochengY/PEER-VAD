import logging
import os

# 全局缓存，避免重复创建 logger 和重复添加 handler
_LOGGER_CACHE = {}

def get_logger(vid_name=None):
    """
    自动返回对应的 logger。
    如果 vid_name 为 None，则返回全局 logger。
    """
    if vid_name in _LOGGER_CACHE:
        return _LOGGER_CACHE[vid_name]

    # 无 vid_name → 返回默认全局 logger
    if vid_name is None:
        logger = logging.getLogger("selfmodify_global")
        if not logger.hasHandlers():
            logger.setLevel(logging.INFO)
            sh = logging.StreamHandler()
            sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            logger.addHandler(sh)
        _LOGGER_CACHE[vid_name] = logger
        return logger

    # 如果传入了 vid_name → 返回对应视频的 logger
    raise ValueError(
        f"Logger for vid '{vid_name}' has not been initialized. "
        f"Call setup_logger(vid_name, VERSION) first."
    )


def setup_logger(vid_name, dataset, VERSION, benchmark):
    """
    为单个视频创建独立 logger，并注册到全局缓存。
    """
    log_dir = f"/data0/data/yhc/new_folder/selfmodify/resource/result/{dataset}/{benchmark}/{vid_name}/logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{vid_name}_{VERSION}.log")

    # 若文件已存在，删除旧文件
    if os.path.exists(log_file):
        os.remove(log_file)

    logger = logging.getLogger(vid_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # 避免重复打印

    # 清空旧 handler
    if logger.hasHandlers():
        logger.handlers.clear()

    # 文件日志
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    # 控制台日志
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(sh)

    # 加入全局 cache
    _LOGGER_CACHE[vid_name] = logger

    return logger, log_file
