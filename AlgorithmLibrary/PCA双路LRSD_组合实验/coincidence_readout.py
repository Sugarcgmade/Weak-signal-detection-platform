"""同一帧互补像素组的光斑响应，使用固定的两种光学尺度。"""

import cv2
import numpy as np


def _group_responses(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pixels = np.asarray(image, dtype=np.float64)
    if pixels.ndim != 2 or min(pixels.shape) < 2 or not np.isfinite(pixels).all():
        raise ValueError("双组响应需要每边至少两个像素的有限二维灰度图。")

    y, x = np.ogrid[:pixels.shape[0], :pixels.shape[1]]
    even = ((x + y) % 2 == 0).astype(np.float64)
    # 任意常量都应得到零响应。先移除共同偏置可避免大直流量在两次卷积相减时损失精度。
    centered = pixels - np.median(pixels)
    even_pixels = even * centered
    odd_pixels = (1 - even) * centered
    offsets = np.arange(-18, 19, dtype=np.float64)

    def smooth_groups(sigma: float) -> tuple[np.ndarray, np.ndarray]:
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernel /= kernel.sum()

        def smooth(values: np.ndarray) -> np.ndarray:
            return cv2.sepFilter2D(values, cv2.CV_64F, kernel, kernel, borderType=cv2.BORDER_REFLECT_101)

        even_mass = smooth(even)
        return smooth(even_pixels) / even_mass, smooth(odd_pixels) / (1 - even_mass)

    even_core, odd_core = smooth_groups(2.0)
    even_background, odd_background = smooth_groups(6.0)
    return even_core - even_background, odd_core - odd_background


def coincidence_readout(image: np.ndarray) -> np.ndarray:
    """取两组独立计算的有符号响应的较小值，正响应需要两组像素同时支持。"""
    even, odd = _group_responses(image)
    return np.minimum(even, odd)


def balanced_mean_readout(image: np.ndarray) -> np.ndarray:
    """同一对模板的算术平均，供检查取较小值的增量作用。"""
    even, odd = _group_responses(image)
    return (even + odd) / 2
