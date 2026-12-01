import hashlib
import numpy as np


def calibration_mask(index):
    return np.array([int(hashlib.sha256(str(v).encode()).hexdigest()[:8],16) % 2 == 0 for v in index])
