"""Display the measured hot-pixel support and its exact completion on one scale."""

from pathlib import Path

import cv2
import numpy as np


def render_hot_support(source: Path, destination: Path) -> bool:
    hot = np.load(source, allow_pickle=False).squeeze().astype(np.float64)
    rows, cols = np.nonzero(hot)
    if (not len(rows) or len(np.unique(rows)) != len(rows) or len(np.unique(cols)) != len(cols)
            or np.any(hot[rows, cols] <= 0)):
        return False

    original = hot[np.ix_(rows, cols)]
    amplitudes = np.sqrt(hot[rows, cols])
    addition = np.outer(amplitudes, amplitudes)
    np.fill_diagonal(addition, 0.0)
    completed = original + addition
    limit = float(completed.max())
    count = len(rows)
    canvas = np.full((343, 798, 3), 255, np.uint8)
    ink = (43, 40, 35)
    paper = np.array([247, 248, 246])
    dark = np.array([89, 73, 19])

    def label(line: str, x: int, y: int, scale: float) -> None:
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 1, cv2.LINE_AA)

    label(f"Same {count} active rows and {count} paired columns in all three panels", 20, 24, 0.56)
    panels = [
        ("Original hot pixels", original, f"rank {np.linalg.matrix_rank(original)}"),
        ("Added at crossings", addition, f"{np.count_nonzero(addition)} added pixels"),
        ("After addition", completed, f"rank {np.linalg.matrix_rank(completed)}"),
    ]
    side = 198
    for index, (title, values, subtitle) in enumerate(panels):
        x, y = 25 + index * 266, 66
        label(title, x, 55, 0.59)
        color = np.rint(paper + (values / limit)[:, :, None] * (dark - paper)).astype(np.uint8)
        canvas[y:y + side, x:x + side] = cv2.resize(color, (side, side), interpolation=cv2.INTER_NEAREST)
        if count <= 24:
            for edge in np.ceil(np.arange(1, count) * side / count).astype(int):
                cv2.line(canvas, (x + edge, y), (x + edge, y + side - 1), (212, 215, 213))
                cv2.line(canvas, (x, y + edge), (x + side - 1, y + edge), (212, 215, 213))
        cv2.rectangle(canvas, (x, y), (x + side - 1, y + side - 1), (173, 178, 176))
        label(subtitle, x, 287, 0.55)
    label("RAW residual", 25, 326, 0.50)
    label("0", 161, 326, 0.49)
    ramp = np.rint(np.linspace(paper, dark, 108)).astype(np.uint8)
    canvas[314:327, 184:292] = ramp
    label(f"{limit:.4g}", 305, 326, 0.49)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError("热像素补全示意图编码失败。")
    destination.parent.mkdir(exist_ok=True)
    encoded.tofile(destination)
    return True
