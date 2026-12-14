"""Hessian Schatten-2 denoising and a paired spot-flux experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import rmtree
from uuid import uuid4

import cv2
import numpy as np

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish, prepare_archive,
    TEMPLATE_DIR, archive_path, render_report, sample_folder, validate_outputs,
)

ROOT = Path(__file__).resolve().parents[2]
METHOD = Path(__file__).resolve().parent.name
WEIGHT = 0.003
GAP_TOL = 1e-5
SQRT2 = np.sqrt(2.0)


def second(x):
    """Forward pure second derivative along axis 0, paper eq. (10a)."""
    out = np.empty_like(x)
    out[:-2] = x[2:] - 2 * x[1:-1] + x[:-2]
    out[-2:] = x[-2] - x[-1]
    return out


def second_adjoint(p):
    out = np.zeros_like(p)
    out[:-2] += p[:-2]
    out[1:-1] -= 2 * p[:-2]
    out[2:] += p[:-2]
    boundary = p[-2] + p[-1]
    out[-2] += boundary
    out[-1] -= boundary
    return out


def hessian(x):
    mixed = np.zeros_like(x)
    mixed[:-1, :-1] = SQRT2 * (x[1:, 1:] - x[1:, :-1] - x[:-1, 1:] + x[:-1, :-1])
    return np.stack((second(x), second(x.T).T, mixed))


def adjoint(p):
    out = second_adjoint(p[0]) + second_adjoint(p[1].T).T
    mixed = SQRT2 * p[2, :-1, :-1]
    out[:-1, :-1] += mixed
    out[1:, :-1] -= mixed
    out[:-1, 1:] -= mixed
    out[1:, 1:] += mixed
    return out


def solve(image, weight=WEIGHT):
    # Accelerated projected gradient on the dual. 128 bounds ||H||².
    p = np.zeros((3, *image.shape))
    v = p
    momentum = 1.0
    for step in range(1, 12001):
        update = v + hessian(image - adjoint(v)) / 128
        update /= np.maximum(1, np.linalg.norm(update, axis=0) / weight)
        if step % 50 == 0:
            z = adjoint(update)
            u = image - z
            hu = hessian(u)
            penalty = weight * np.linalg.norm(hu, axis=0).sum()
            primal = 0.5 * np.sum(z * z) + penalty
            gap = penalty - np.sum(hu * update)
            if gap <= GAP_TOL * max(primal, np.finfo(float).tiny):
                return u, dict(iterations=step, primal=float(primal), gap=float(gap))
        next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        v = update + (momentum - 1) / next_momentum * (update - p)
        p, momentum = update, next_momentum
    raise RuntimeError("Duality gap exceeded the declared tolerance")


def flux_fit(image, target):
    # Oracle template shape with unit mass. Neither fit receives the true flux.
    template = target / target.sum()
    y, x = np.indices(image.shape, dtype=float)
    plane = np.column_stack((np.ones(image.size), x.ravel()-x.mean(), y.ravel()-y.mean()))
    design = np.column_stack((plane, template.ravel()))
    original = np.linalg.lstsq(design, image.ravel(), rcond=None)[0][-1]
    # Keep each valid stencil, eliminating the boundary response of an affine plane.
    def interior(a):
        yy, xx, xy = hessian(a)
        return np.concatenate((yy[:-2].ravel(), xx[:, :-2].ravel(), xy[:-1, :-1].ravel()))
    hp = interior(template)
    curvature = np.dot(hp, interior(image)) / np.dot(hp, hp)
    return dict(true_flux=float(target.sum()), original_fit=float(original), curvature_fit=float(curvature))


def read_frames():
    samples, hashes, errors = [], {}, []
    for level in ("提亮", "再提亮"):
        folder = ROOT / "输入图像" / "ichoose_less" / f"多弱光斑_复杂噪声_2448x2048_{level}" / "001"
        try:
            meta_path = folder / "metadata.json"
            metadata = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            hashes[meta_path.relative_to(ROOT).as_posix()] = sha256(meta_path.read_bytes()).hexdigest()
            frames = {}
            for key, name in metadata["files"].items():
                path = folder / name
                data = path.read_bytes()
                hashes[path.relative_to(ROOT).as_posix()] = sha256(data).hexdigest()
                frames[key] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
                if frames[key] is None or frames[key].shape != (2048, 2448) or not np.isfinite(frames[key]).all():
                    raise ValueError(f"invalid frame {name}")
            targets = metadata["config"]["targets"]["items"]
            if len(targets) != 5:
                raise ValueError("expected 5 spots")
            for i, spot in enumerate(targets, 1):
                cx, cy = map(round, spot["position"])
                box = [cx-32, cy-32, cx+33, cy+33]
                crops = {k: a[box[1]:box[3], box[0]:box[2]].astype(float) for k, a in frames.items()}
                if any(a.shape != (65, 65) for a in crops.values()) or crops["T"].sum() <= 0:
                    raise ValueError(f"invalid crop {box}")
                if not np.allclose(crops["D"], crops["B"] + crops["T"] + crops["N"], rtol=0, atol=1e-8):
                    raise ValueError("source component identity failed")
                source = (folder / metadata["files"]["D"]).relative_to(ROOT).as_posix()
                samples.append((level, i, source, box, crops))
        except (ValueError, OSError, KeyError) as exc:
            errors.append(f"{level}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    return samples, hashes


def image_pair(path, data, low, high):
    preview = np.uint8(np.clip(np.rint(255 * (data-low) / (high-low)), 0, 255))
    for destination, image in ((path, data.astype(np.float32)), (path.with_name(path.stem+"_预览.png"), preview)):
        ok, encoded = cv2.imencode(destination.suffix, image)
        if not ok:
            raise OSError(destination)
        encoded.tofile(destination)


def execute(exp_id, question=None):
    if not re.fullmatch(r"EXP_[0-9]{4}", exp_id):
        raise ValueError("use EXP_ followed by four digits")
    purpose, label = "二阶曲率分解与局部测光", "两档亮度五光斑"
    parent = ROOT / "输出与评价" / METHOD
    out = archive_path(parent / exp_id, purpose, label, question)
    config_path = ROOT / "实验管理" / f"{METHOD}_{exp_id}.yaml"
    if config_path.exists() or any(parent.glob(exp_id+"_*")):
        raise FileExistsError(exp_id)
    suite, hashes = read_frames()
    rng = np.random.default_rng(20)
    a, p = rng.normal(size=(7, 9)), rng.normal(size=(3, 7, 9))
    defect = float(abs(np.sum(hessian(a) * p) - np.sum(a * adjoint(p))))
    if defect > 1e-10:
        raise ValueError("adjoint check failed")
    rel = out.relative_to(ROOT).as_posix()
    report = f"{exp_id}_{label}_10张.md"
    output = dict(directory=rel, report=f"{rel}/{report}", numerical_record=f"{rel}/run.json", samples={})
    rows, inputs = [], []
    ranges = {"D_原图": [0, .065], "U_平滑分量": [0, .065], "R_残差": [-.02, .02], "T_光斑真值": [0, .05]}
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = (out.parent / f".{exp_id}-{uuid4().hex}").resolve()
    if stage.parent != out.parent.resolve():
        raise ValueError("暂存目录超出归档位置。")
    stage.mkdir()
    try:
        for n, (level, spot, source, box, frames) in enumerate(suite, 1):
            key = f"{n:03d}"
            d, b, t = (frames[k] for k in "DBT")
            u, opt = solve(d)
            u0, opt0 = solve(d-t)
            ap = np.s_[24:41, 24:41]
            retention = float((u-u0)[ap].sum()/t[ap].sum())
            residual = d-u
            fit = flux_fit(d, t)
            rmse = lambda image: float(np.sqrt(np.mean((image-(b+t))**2)))
            row = dict(sample_id=key, level=level, spot=spot, crop_xyxy=box, original_rmse=rmse(d),
                       smooth_rmse=rmse(u), retained_fraction=retention, input_solve=opt, removed_solve=opt0,
                       saved_identity_max=float(np.max(np.abs(d-u.astype(np.float32).astype(float)
                                                            -residual.astype(np.float32).astype(float)))), **fit)
            for name in ("original_fit", "curvature_fit"):
                row[name+"_rel_error"] = abs(row[name]/row["true_flux"]-1)
            rows.append(row)
            inputs.append(dict(sample_id=key, name=f"{level} · 光斑 {spot}", image=source,
                               annotations=str(Path(source).with_name("metadata.json").as_posix()),
                               settings=dict(crop_xyxy_exclusive=box, target_index_one_based=spot)))
            sub = sample_folder(stage, key)
            output["samples"][key] = {}
            for role, name, array in zip(("original","smooth","residual","truth"), ranges, (d, u, residual, t), strict=True):
                path = sub / (name+".tif")
                image_pair(stage/path, array, *ranges[name])
                output["samples"][key][role] = f"{rel}/{path.as_posix()}"
            print(key, level, spot, round(retention, 4), flush=True)
        stats = {}
        for level in ("提亮","再提亮"):
            group = [r for r in rows if r["level"] == level]
            stats[level] = {k: float(np.median([r[k] for r in group])) for k in
                            ("retained_fraction","original_fit_rel_error","curvature_fit_rel_error","original_rmse","smooth_rmse")}
        def col(title, field, reason):
            return {"title":title, "reason":reason, "values":{r["sample_id"]:r[field] for r in rows}}
        numerical = dict(samples=rows, group_medians=stats, adjoint_defect=defect)
        (stage/"run.json").write_text(json.dumps(numerical, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        summary = "两个亮度版本各取同一场景五个光斑，固定参数求出平滑图 U 和有符号残差 R。"
        for level, vals in stats.items():
            summary += f"{level}版本的孔径信号留在 U 的比例中位数为 {vals['retained_fraction']:.1%}。"
        content = dict(kind="comparison", summary=summary,
            confirmed="所有裁块的求解均通过原始–对偶间隙检查。两档已知形状测光的通量绝对相对误差中位数"
                + "，".join(f"{k}为原域拟合 {v['original_fit_rel_error']:.1%}、二阶拟合 {v['curvature_fit_rel_error']:.1%}" for k,v in stats.items())+"。",
            uncertain="两档图共用场景与种子。已知位置与光斑形状给出了理想化测光条件，结果只适用于这批局部样本。",
            sections=[dict(title="如何读图",body="每格 65×65 像素，D 与 U 共用 [0, 0.065] 显示范围。R 用 [−0.02, 0.02]，中灰代表零。T 用 [0, 0.05]。计算读取原始浮点强度。"),
                      dict(title="信号去向",body="中心 17×17 内取 U(D)−U(D−T) 的积分除以 T 的积分。其余份额进入 R。D−T 保留原图同一噪声，包含原光斑对应的散粒波动。"),
                      dict(title="模型来源",body="[Lefkimmiatis 等，IEEE TIP 2013](https://doi.org/10.1109/TIP.2013.2237919)。复现恒等观测、无强度约束的 HS2 去噪目标。")])
        config = dict(experiment_id=exp_id, purpose=purpose, sample_short_name=label,
            method=dict(version="HS2-1.0", directory=f"AlgorithmLibrary/{METHOD}", entry_point=__spec__.name,
                        parameters=dict(weight=WEIGHT, relative_primal_dual_gap=GAP_TOL, max_iterations=12000,
                                        step=1/128, aperture_side=17, crop_side=65, preview_ranges=ranges),
                        source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                        software=dict(numpy=np.__version__, opencv=cv2.__version__)),
            inputs=dict(samples=inputs, sha256=hashes), output=output, reader_report=content,
            evaluation=dict(scope="已知位置光斑分解与通量测量",report_columns=[
                col("U 的孔径信号份额","retained_fraction","同噪声代数对照追踪光斑去向"),
                col("D 的 RMSE","original_rmse","以 B+T 为参考，单位同输入"),
                col("U 的 RMSE","smooth_rmse","以 B+T 为参考，单位同输入"),
                col("原域通量相对误差（绝对值）","original_fit_rel_error","同一单位通量模板，已知形状与中心"),
                col("二阶通量相对误差（绝对值）","curvature_fit_rel_error","同一单位通量模板，已知形状与中心")]))
        prepare_archive(stage, config, config_path)
        (stage/report).write_text(render_report(stage, config, config_path, TEMPLATE_DIR), encoding="utf-8")
        validate_outputs(stage, output)
        serialized = json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
        with config_path.open("x", encoding="utf-8") as f:
            try:
                f.write(serialized)
                f.flush()
                stage.rename(out)
            except BaseException:
                f.close()
                config_path.unlink(missing_ok=True)
                raise
    finally:
        if stage.exists() and stage.parent == out.parent.resolve():
            rmtree(stage)
    refresh_after_publish(ROOT)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    execute(args.experiment_id, args.question)
