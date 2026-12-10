import threading
from typing import Optional

class ThreadSafeSingleton(type):
    _instances = {}
    _singleton_lock = threading.Lock()

    def __call__(cls, *args, **kwargs):
        # double-checked locking pattern (https://en.wikipedia.org/wiki/Double-checked_locking)
        if cls not in cls._instances:
            with cls._singleton_lock:
                if cls not in cls._instances:
                    cls._instances[cls] = super(ThreadSafeSingleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]
from dataclasses import dataclass


class P(metaclass=ThreadSafeSingleton):
    max_samples_on_gpu: Optional[int] = 1024
    default_test_batch_size: Optional[int] = 1024
    