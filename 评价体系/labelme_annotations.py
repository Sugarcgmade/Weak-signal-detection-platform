"""Read native ROI annotations or adapt Labelme rectangle exports in memory."""

import json
from collections.abc import Mapping
from math import ceil, floor
from pathlib import Path, PureWindowsPath


def load_annotation(annotation: str | Path | Mapping[str, object]) -> Mapping[str, object]:
    """Return annotation data in the evaluation tools' ROI format."""
    if isinstance(annotation, (str, Path)):
        annotation = json.loads(Path(annotation).read_text(encoding="utf-8-sig"))
    if not isinstance(annotation, Mapping):
        raise ValueError("Annotation must be a JSON object.")
    if "image_id" in annotation or "shapes" not in annotation:
        return annotation

    image_path = annotation.get("imagePath")
    if not isinstance(image_path, str) or not image_path.strip():
        raise ValueError("Labelme annotation needs an imagePath naming the original image.")
    image_id = PureWindowsPath(image_path).stem
    if not image_id or image_id == "..":
        raise ValueError("Labelme imagePath must name the original image file.")

    height, width = annotation.get("imageHeight"), annotation.get("imageWidth")
    if type(height) is not int or type(width) is not int or min(height, width) <= 0:
        raise ValueError("Labelme imageHeight and imageWidth must be positive integers.")

    shapes = annotation["shapes"]
    if not isinstance(shapes, list):
        raise ValueError("Labelme shapes must be an array.")

    boxes = []
    for index, shape in enumerate(shapes):
        name = f"Labelme shape {index} in {image_id!r}"
        if not isinstance(shape, Mapping) or not isinstance(shape.get("shape_type"), str):
            raise ValueError(f"{name} needs a shape_type.")
        if shape["shape_type"] == "rectangle":
            boxes.append(_rectangle(shape.get("points"), width, height, name))
    if shapes and not boxes:
        raise ValueError("Labelme annotation contains shapes but no rectangles. Use the rectangle tool.")

    return {"image_id": image_id, "image_height": height, "image_width": width, "rois": boxes}


def _rectangle(points: object, width: int, height: int, name: str) -> dict[str, int]:
    if not isinstance(points, list) or len(points) != 2 or any(
        not isinstance(point, list) or len(point) != 2 for point in points
    ):
        raise ValueError(f"{name} must have two [x, y] corners.")
    if any(type(coordinate) not in (int, float) for point in points for coordinate in point):
        raise ValueError(f"{name} needs numeric corner coordinates.")

    (x0, y0), (x1, y1) = points
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"{name} lies outside the image, has non-finite coordinates, or is empty.")

    x, y = floor(left), floor(top)
    return {"x": x, "y": y, "w": ceil(right) - x, "h": ceil(bottom) - y}
