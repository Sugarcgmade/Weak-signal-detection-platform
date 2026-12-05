"""生成固定种子的弱光配对场景，并准备一个实拍对照。"""

from dataclasses import dataclass
from hashlib import sha256
from math import ceil, cos, sin
from pathlib import Path

import cv2
import numpy as np

from AlgorithmLibrary.IPI.run import ROOT, matlab_grayscale, read_input_image
from 评价体系.labelme_annotations import load_annotation
from 评价体系.scrg_bsf import read_roi


@dataclass(frozen=True)
class PilotSample:
    sample_id: str
    name: str
    group: str
    image: np.ndarray
    annotation: dict
    provenance: dict
    truth: dict[str, np.ndarray]


def _sample(
    index: int, name: str, group: str, image: np.ndarray, boxes: list[tuple], provenance: dict,
    truth: dict[str, np.ndarray],
) -> PilotSample:
    sample_id = f"{index:03d}"
    height, width = image.shape
    annotation = {
        "image_id": sample_id, "image_height": height, "image_width": width,
        "rois": [{"x": x, "y": y, "w": right - x, "h": bottom - y} for x, y, right, bottom in boxes],
    }
    if not image.size or not np.isfinite(image).all():
        raise ValueError(f"样本 {sample_id} 须为非空、像素有限的灰度图。")
    for roi_index in range(len(boxes)):
        read_roi(annotation, height, width, roi_index)
    return PilotSample(sample_id, name, group, image, annotation, provenance, truth)


def _gaussian(x, y, center_x, center_y, sigma_x, sigma_y, peak):
    return peak * np.exp(-0.5 * (((x - center_x) / sigma_x) ** 2 + ((y - center_y) / sigma_y) ** 2))


def _synthetic_pair(
    first: int, scene: dict, shape: tuple[int, int], settings: dict, profile_digest: str,
) -> list[PilotSample]:
    seed = scene["seed"]
    names = ("background", "targets", "prnu", "background_shot", "target_shot", "dark", "hot", "read")
    streams = {
        name: np.random.default_rng(np.random.SeedSequence([seed, index]))
        for index, name in enumerate(names)
    }
    height, width = shape
    ys, xs = np.indices(shape, dtype=np.float64)
    field_rng = streams["background"]
    angle = field_rng.uniform(0, 2 * np.pi)
    rotated = (xs / (width - 1) - 0.5) * cos(angle) + (ys / (height - 1) - 0.5) * sin(angle)
    start, end = settings["background"]
    background = start + (end - start) * (rotated - rotated.min()) / np.ptp(rotated)
    for peak in settings["background_gaussian_peaks"]:
        x, y = field_rng.uniform(0.2, 0.8, 2) * (width, height)
        sx, sy = field_rng.uniform(*settings["background_sigma_fraction"], 2) * (width, height)
        background += _gaussian(xs, ys, x, y, sx, sy, peak)

    if scene["texture"] == "edge_stripe":
        edge = min(shape) * (rotated - field_rng.uniform(-0.15, 0.15))
        jump = field_rng.uniform(*settings["texture_edge_amplitude"])
        background += 0.5 * jump * (1 + np.tanh(edge / settings["texture_edge_blur_pixels"]))
        stripe = -(xs - width / 2) * sin(angle) + (ys - height / 2) * cos(angle)
        period = field_rng.uniform(*settings["texture_stripe_period_pixels"])
        phase = field_rng.uniform(0, 2 * np.pi)
        background += settings["texture_stripe_amplitude"] * np.sin(2 * np.pi * stripe / period + phase)

    target, boxes, target_records = np.zeros(shape), [], []
    target_rng = streams["targets"]
    orientation = target_rng.integers(0, 2, 2)
    for index, peak in enumerate(scene["peaks"]):
        low, high = settings["target_low_coordinate"]
        x, y = map(int, target_rng.integers(low, high, size=2, endpoint=True))
        if (orientation[0] + index) % 2:
            x = width - 1 - x
        if (orientation[1] + index) % 2:
            y = height - 1 - y
        sx, sy = map(float, target_rng.uniform(*settings["target_sigma_range"], 2))
        target += _gaussian(xs, ys, x, y, sx, sy, peak)
        padding_x, padding_y = ceil(sx * settings["target_roi_sigma"]), ceil(sy * settings["target_roi_sigma"])
        boxes.append((x - padding_x, y - padding_y, x + padding_x + 1, y + padding_y + 1))
        target_records.append({"pixel_center_index_xy": [x, y], "sigma_xy": [sx, sy], "peak": peak})

    # Poisson splitting permits paired background counts and independent target counts.
    scale = settings["photon_scale"]
    gain = np.maximum(0, streams["prnu"].normal(1.0, settings["prnu_sigma"], shape))
    gain /= gain.mean()
    counts = streams["background_shot"].poisson(background * gain * scale)
    counts += streams["dark"].poisson(settings["dark_current"] * scale, size=shape)
    blank = counts / scale + streams["read"].normal(0, settings["gaussian_sigma"], shape)
    hot_count = round(blank.size * settings["hot_pixel_fraction"])
    hot_indices = streams["hot"].choice(blank.size, size=hot_count, replace=False)
    blank.flat[hot_indices] += settings["hot_pixel_intensity"]
    positive = blank + streams["target_shot"].poisson(target * gain * scale) / scale

    samples = []
    texture = "平滑" if scene["texture"] == "smooth" else "边缘条纹"
    for pair_index, (pixels, signal, rois, targets) in enumerate(
        ((positive, target, boxes, target_records), (blank, np.zeros(shape), [], []))
    ):
        label = "有斑" if pair_index == 0 else "无斑"
        provenance = {
            "scene_seed": seed, "texture": scene["texture"], "pair_role": "positive" if pair_index == 0 else "blank",
            "paired_sample_id": f"{first + 1 - pair_index:03d}",
            "rng": "NumPy default_rng(SeedSequence([scene_seed, stream_index]))",
            "streams": dict(zip(names, range(len(names)))),
            "profile_path": settings["source_profile"], "profile_sha256": profile_digest, "targets": targets,
        }
        truth = {"B": background, "T": signal, "N": pixels - background - signal}
        name = f"场景 {(first + 1) // 2} · {texture} · {label}"
        samples.append(_sample(first + pair_index, name, "synthetic", pixels, rois, provenance, truth))
    return samples


def _real_sample(index: int, shape: tuple[int, int], settings: dict) -> PilotSample:
    image_path, annotation_path = (ROOT / settings[key] for key in ("image", "annotation"))
    image_bytes, annotation_bytes = image_path.read_bytes(), annotation_path.read_bytes()
    gray = matlab_grayscale(read_input_image(image_bytes))
    annotation = load_annotation(annotation_path)
    roi_index = settings["roi_index"]
    left, top, right, bottom = read_roi(annotation, *gray.shape, roi_index)
    factor = settings["downsample"]
    height, width = shape
    y0 = (top + bottom - height * factor) // 2
    x0 = (left + right - width * factor) // 2
    y1, x1 = y0 + height * factor, x0 + width * factor
    if not (0 <= x0 <= left < right <= x1 <= gray.shape[1] and 0 <= y0 <= top < bottom <= y1 <= gray.shape[0]):
        raise ValueError("实拍裁剪须在图内且保留所选原标注。")
    for other in range(len(annotation["rois"])):
        if other != roi_index:
            bx0, by0, bx1, by1 = read_roi(annotation, *gray.shape, other)
            if max(x0, bx0) < min(x1, bx1) and max(y0, by0) < min(y1, by1):
                raise ValueError("当前实拍裁剪与其他已标注区域重叠。")
    pixels = cv2.resize(gray[y0:y1, x0:x1].astype(np.float64), (width, height), interpolation=cv2.INTER_AREA)
    box = ((left - x0) // factor, (top - y0) // factor, ceil((right - x0) / factor), ceil((bottom - y0) / factor))
    return _sample(index, "实拍 PWM100 · 第 2 框裁剪", "real", pixels, [box], {
        "source_image": settings["image"], "source_annotation": settings["annotation"],
        "source_image_sha256": sha256(image_bytes).hexdigest(),
        "source_annotation_sha256": sha256(annotation_bytes).hexdigest(),
        "source_roi_index": roi_index, "source_roi_xyxy": [left, top, right, bottom],
        "source_dtype": str(gray.dtype), "source_shape": gray.shape,
        "crop_xyxy": [x0, y0, x1, y1], "downsample": factor, "interpolation": "INTER_AREA",
    }, {})


def prepare_samples(design: dict) -> list[PilotSample]:
    shape = tuple(design["shape"])
    settings = design["synthetic"]
    samples, errors = [], []
    try:
        profile_digest = sha256((ROOT / settings["source_profile"]).read_bytes()).hexdigest()
    except OSError as error:
        errors.append(str(error))
    else:
        for index, scene in enumerate(settings["scenes"]):
            try:
                samples.extend(_synthetic_pair(2 * index + 1, scene, shape, settings, profile_digest))
            except (KeyError, TypeError, ValueError) as error:
                errors.append(f"合成种子 {scene['seed']}，{error}")
    try:
        samples.append(_real_sample(2 * len(settings["scenes"]) + 1, shape, design["real"]))
    except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
        errors.append(f"实拍，{error}")
    if errors:
        raise ValueError("输入预检未通过。\n" + "\n".join(errors))
    return samples
