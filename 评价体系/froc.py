"""Evaluate one group of target maps and annotations with an FROC sweep."""

import json
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import hypot, isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from .froc_detector import Candidate, TargetMap, detect_components, load_target_map


_NCE_LIMIT = 0.5


@dataclass(frozen=True, slots=True)
class TruthBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def diagonal(self) -> float:
        return hypot(self.w, self.h)


@dataclass(frozen=True, slots=True)
class Match:
    candidate_index: int
    truth_index: int
    nce: float


@dataclass(frozen=True, slots=True)
class ImagePoint:
    image_id: str
    mean: float
    std: float
    threshold: float
    candidates: tuple[Candidate, ...]
    matches: tuple[Match, ...]
    unmatched_candidates: tuple[int, ...]
    unmatched_truth: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FrocPoint:
    k: float
    pd: float | None
    fppi: float
    tp: int
    fp: int
    fn: int
    images: tuple[ImagePoint, ...]


def _read_annotation(
    annotation: str | Path | Mapping[str, object], shape: tuple[int, int]
) -> tuple[str, tuple[TruthBox, ...]]:
    if isinstance(annotation, (str, Path)):
        annotation = json.loads(Path(annotation).read_text(encoding="utf-8-sig"))
    if not isinstance(annotation, Mapping):
        raise ValueError("Annotation must be a JSON object.")

    height, width = shape
    image_id = annotation.get("image_id")
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("Annotation image_id must be a nonempty string.")
    dimensions = annotation.get("image_height"), annotation.get("image_width")
    if any(isinstance(size, bool) or not isinstance(size, Integral) for size in dimensions) or dimensions != shape:
        raise ValueError(f"Annotation {image_id!r} dimensions differ from the target map.")

    if "rois" in annotation and "roi" not in annotation:
        entries = annotation["rois"]
        if not isinstance(entries, (list, tuple)):
            raise ValueError("rois must be an array of rectangles.")
    elif "roi" in annotation and "rois" not in annotation:
        entries = [annotation["roi"]]
    else:
        raise ValueError("Annotation must contain one of roi or rois.")

    boxes = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Annotation {image_id!r} rectangle {index} must be an object.")
        coords = tuple(entry.get(key) for key in ("x", "y", "w", "h"))
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in coords):
            raise ValueError(f"Annotation {image_id!r} rectangle {index} needs integer x, y, w and h.")
        x, y, w, h = map(int, coords)
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError(f"Annotation {image_id!r} rectangle {index} lies outside the map or is empty.")
        boxes.append(TruthBox(x, y, w, h))
    return image_id, tuple(boxes)


def _augment_match(
    start: int,
    edges: list[dict[int, float]],
    assigned: list[int | None],
    owners: dict[int, int],
) -> None:
    queue = deque([start])
    reached: dict[int, int] = {}
    while queue:
        truth = queue.popleft()
        for candidate in edges[truth]:
            if candidate in reached:
                continue
            reached[candidate] = truth
            if candidate in owners:
                queue.append(owners[candidate])
                continue

            # A free candidate completes an augmenting path. Reassign its pairs backwards.
            next_candidate: int | None = candidate
            while next_candidate is not None:
                truth = reached[next_candidate]
                previous_candidate = assigned[truth]
                assigned[truth] = next_candidate
                owners[next_candidate] = truth
                next_candidate = previous_candidate
            return


def match_candidates(
    candidates: Sequence[Candidate], truth_boxes: Sequence[TruthBox]
) -> tuple[Match, ...]:
    """Find a deterministic maximum-cardinality one-to-one NCE matching."""
    if not candidates or not truth_boxes:
        return ()

    centers = np.asarray([candidate.center for candidate in candidates])
    edges = []
    for box in truth_boxes:
        cx, cy = box.center
        distances = np.hypot(centers[:, 0] - cx, centers[:, 1] - cy) / box.diagonal
        allowed = np.flatnonzero(distances <= _NCE_LIMIT).tolist()
        neighbors = sorted(allowed, key=lambda index: (distances[index], index))
        edges.append({index: float(distances[index]) for index in neighbors})

    assigned: list[int | None] = [None] * len(truth_boxes)
    owners: dict[int, int] = {}
    for truth in range(len(truth_boxes)):
        _augment_match(truth, edges, assigned, owners)
    return tuple(
        Match(candidate, truth, edges[truth][candidate])
        for truth, candidate in enumerate(assigned)
        if candidate is not None
    )


def _scan_values(k_start: float, k_stop: float, k_step: float) -> Iterable[float]:
    values = []
    for value in (k_start, k_stop, k_step):
        if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
            raise ValueError("k_start, k_stop and k_step must be finite numbers.")
        try:
            exact = Fraction(str(value))
            finite = isfinite(float(exact))
        except (ValueError, OverflowError) as error:
            raise ValueError("k_start, k_stop and k_step must be finite numbers.") from error
        if not finite:
            raise ValueError("k_start, k_stop and k_step must be finite numbers.")
        values.append(exact)

    start, stop, step = values
    if step <= 0 or stop < start:
        raise ValueError("Require k_step > 0 and k_start <= k_stop.")

    previous = None
    for index in range((stop - start) // step + 1):
        k = float(start + index * step)
        if previous is not None and k <= previous:
            raise ValueError("k_step is too small to distinguish successive k values.")
        yield k
        previous = k


def _evaluate_image(
    image_id: str, target_map: TargetMap, truth_boxes: tuple[TruthBox, ...], k: float
) -> ImagePoint:
    detection = detect_components(target_map, k)
    matches = match_candidates(detection.candidates, truth_boxes)
    matched_candidates = {pair.candidate_index for pair in matches}
    matched_truth = {pair.truth_index for pair in matches}
    return ImagePoint(
        image_id, target_map.mean, target_map.std, detection.threshold, detection.candidates, matches,
        tuple(index for index in range(len(detection.candidates)) if index not in matched_candidates),
        tuple(index for index in range(len(truth_boxes)) if index not in matched_truth),
    )


def evaluate_froc(
    samples: Iterable[tuple[str | Path | np.ndarray, str | Path | Mapping[str, object]]],
    *,
    k_start: float,
    k_stop: float,
    k_step: float,
) -> tuple[FrocPoint, ...]:
    """Sweep k for one group of (target map, ROI annotation) pairs."""
    prepared = []
    ids = set()
    for source, annotation in samples:
        target_map = load_target_map(source)
        image_id, boxes = _read_annotation(annotation, target_map.pixels.shape)
        if image_id in ids:
            raise ValueError(f"Duplicate annotation image_id in the group: {image_id!r}.")
        ids.add(image_id)
        prepared.append((image_id, target_map, boxes))
    if not prepared:
        raise ValueError("An FROC group must contain at least one image.")

    points = []
    truth_count = sum(len(boxes) for _, _, boxes in prepared)
    for k in _scan_values(k_start, k_stop, k_step):
        images = tuple(_evaluate_image(image_id, image, boxes, k) for image_id, image, boxes in prepared)
        tp = sum(len(image.matches) for image in images)
        fp = sum(len(image.unmatched_candidates) for image in images)
        fn = truth_count - tp
        pd = tp / truth_count if truth_count else None
        points.append(FrocPoint(k, pd, fp / len(prepared), tp, fp, fn, images))
    return tuple(points)
