"""Show one FROC curve and the counts for the selected threshold."""

import argparse
import tkinter as tk
from tkinter import ttk

from .froc import FrocPoint, evaluate_froc


class FrocView(ttk.Frame):
    def __init__(self, master: tk.Misc, points: tuple[FrocPoint, ...]):
        super().__init__(master, padding=16)
        self._points = points
        self._chart = tk.Canvas(
            self, width=640, height=400, background="#ffffff",
            highlightthickness=1, highlightbackground="#cbd6da",
        )
        self._chart.pack(fill="both", expand=True)

        controls = ttk.Frame(self, padding=(0, 14, 0, 0))
        controls.pack(fill="x")
        ttk.Label(controls, text="阈值系数 k").pack(side="left")
        self._selector = ttk.Combobox(
            controls, values=tuple(str(point.k) for point in points), state="readonly", width=14,
        )
        self._selector.pack(side="left", padx=(8, 0))
        self._selector.current(0)

        self._counts = tk.StringVar(master=self)
        ttk.Label(controls, textvariable=self._counts, font="TkFixedFont").pack(side="right")
        self._selector.bind("<<ComboboxSelected>>", self._refresh)
        self._chart.bind("<Configure>", self._draw)
        self._refresh()

    def _refresh(self, _event=None) -> None:
        selected = self._points[self._selector.current()]
        self._counts.set(f"TP {selected.tp}    FP {selected.fp}    FN {selected.fn}")
        self._draw()

    def _draw(self, _event=None) -> None:
        canvas = self._chart
        left, top = 64, 24
        right, bottom = canvas.winfo_width() - 28, canvas.winfo_height() - 56
        if right <= left or bottom <= top:
            return
        canvas.delete("all")

        max_fppi = max(point.fppi for point in self._points) or 1.0
        ink, grid, accent = "#283b41", "#e3eaed", "#006e73"
        for tick in range(6):
            fraction = tick / 5
            x = left + fraction * (right - left)
            y = bottom - fraction * (bottom - top)
            canvas.create_line(x, top, x, bottom, fill=grid)
            canvas.create_line(left, y, right, y, fill=grid)
            canvas.create_text(x, bottom + 14, text=f"{fraction * max_fppi:.3g}", fill=ink, font="TkFixedFont")
            canvas.create_text(left - 9, y, text=f"{fraction:g}", anchor="e", fill=ink, font="TkFixedFont")

        canvas.create_line(left, top, left, bottom, right, bottom, fill=ink)
        canvas.create_text(18, (top + bottom) / 2, text="Pd", angle=90, fill=ink)
        canvas.create_text((left + right) / 2, bottom + 38, text="FPPI", fill=ink)

        if self._points[0].pd is None:
            canvas.create_text(
                (left + right) / 2, (top + bottom) / 2, text="本组没有真值目标，Pd 无法计算", fill=ink,
            )
            return

        locations = [
            (left + point.fppi / max_fppi * (right - left), bottom - point.pd * (bottom - top))
            for point in self._points
        ]
        if len(locations) > 1:
            canvas.create_line(*locations, fill=accent, width=2)
        for x, y in locations:
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=accent, outline="")
        x, y = locations[self._selector.current()]
        canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill=accent, outline="white", width=2)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="计算并展示一组目标分量图的 FROC 曲线。")
    parser.add_argument(
        "--sample", nargs=2, action="append", required=True, metavar=("目标分量图", "标注JSON"),
        help="指定一对图像与标注。同组多张图可重复指定。",
    )
    parser.add_argument("--k-start", type=float, required=True, help="k 扫描起点")
    parser.add_argument("--k-stop", type=float, required=True, help="k 扫描终点")
    parser.add_argument("--k-step", type=float, required=True, help="k 扫描步长")
    args = parser.parse_args(argv)

    try:
        points = evaluate_froc(args.sample, k_start=args.k_start, k_stop=args.k_stop, k_step=args.k_step)
        root = tk.Tk()
    except (ValueError, OSError, tk.TclError) as error:
        parser.error(str(error))

    root.title("FROC · WeakLightLab")
    root.minsize(480, 340)
    FrocView(root, points).pack(fill="both", expand=True)
    root.mainloop()


if __name__ == "__main__":
    main()
