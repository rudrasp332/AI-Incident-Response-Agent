
import os
import psutil


def get_memory_usage():
    """
    Get current Python process memory usage.
    """

    process = psutil.Process(os.getpid())

    memory_bytes = process.memory_info().rss

    memory_mb = memory_bytes / (1024 * 1024)

    return round(memory_mb, 2)


def check_memory_limit(limit_mb=512):
    memory = get_memory_usage()

    return {
        "memory_mb": memory,
        "limit_mb": limit_mb,
        "within_limit": memory < limit_mb
    }
