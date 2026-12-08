from paths import WORK_ROOT
import logging
import os

# Cache loggers globally to avoid duplicate instances and handlers.
_LOGGER_CACHE = {}

def get_logger(vid_name=None):
    """
    Return the matching logger.
    Return the global logger when vid_name is None.
    """
    if vid_name in _LOGGER_CACHE:
        return _LOGGER_CACHE[vid_name]

    # Without a video name, return the default global logger.
    if vid_name is None:
        logger = logging.getLogger("selfmodify_global")
        if not logger.hasHandlers():
            logger.setLevel(logging.INFO)
            sh = logging.StreamHandler()
            sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            logger.addHandler(sh)
        _LOGGER_CACHE[vid_name] = logger
        return logger

    # Return the per-video logger when a video name is provided.
    raise ValueError(
        f"Logger for vid '{vid_name}' has not been initialized. "
        f"Call setup_logger(vid_name, VERSION) first."
    )


def setup_logger(vid_name, dataset, VERSION, benchmark):
    """
    Create a dedicated video logger and register it in the global cache.
    """
    log_dir = f"{WORK_ROOT}/resource/result/{dataset}/{benchmark}/{vid_name}/logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{vid_name}_{VERSION}.log")

    # Remove the old log file if it already exists.
    if os.path.exists(log_file):
        os.remove(log_file)

    logger = logging.getLogger(vid_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # Avoid duplicate output

    # Remove existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    # File logging
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    # Console logging
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(sh)

    # Register in the global cache
    _LOGGER_CACHE[vid_name] = logger

    return logger, log_file
