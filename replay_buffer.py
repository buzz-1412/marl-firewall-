import random
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=int(capacity))

    def push(self, s, a, r, s2, done):
        # Store done to correctly compute target values
        self.buffer.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, done = zip(*batch)
        return s, a, r, s2, done

    def __len__(self):
        return len(self.buffer)


def compute_epsilon(anomaly_score, eps_min=0.05, eps_max=0.90):
    """
    State-aware epsilon-greedy:
    anomaly_score in [0,1] -> higher anomaly => more exploration
    """
    try:
        a = float(anomaly_score)
    except Exception:
        a = 0.0
    a = max(0.0, min(1.0, a))
    return eps_max - (eps_max - eps_min) * a
