import cv2
import numpy as np


def ensure_binary_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    if mask.shape != (height, width):
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def dilate_mask(mask: np.ndarray, dilation: int) -> np.ndarray:
    if dilation <= 0:
        return mask
    kernel_size = max(1, int(dilation))
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)
