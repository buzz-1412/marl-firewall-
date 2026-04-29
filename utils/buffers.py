from collections import deque
import numpy as np

class RollingBuffer:
    def __init__(self, size):
        self.size = size
        self.buffer = deque(maxlen=size)

    def append(self, value):
        self.buffer.append(value)

    def get_avg(self):
        if not self.buffer:
            return 0.0
        return float(np.mean(self.buffer))

    def reset(self):
        self.buffer.clear()
