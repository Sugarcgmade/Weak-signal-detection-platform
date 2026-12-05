"""Post-hoc aperture and shape checks on the frozen HS2 study."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from AlgorithmLibrary.Common.archive import compose
from .hessian_study import ROOT, adjoint, hessian, read_frames, solve


def check_solver():
    rng = np.random.default_rng(12)
    u = rng.normal(size=(9, 11))
    hu = hessian(u)
    p = 0.003 * hu / np.maximum(np.linalg.norm(hu, axis=0), 1e-15)
    estimate, cert = solve(u + adjoint(p))
    error = np.linalg.norm(estimate-u)
    if error > np.sqrt(2*max(0, cert["gap"])) + 1e-10:
        raise ValueError("manufactured optimum failed")
    return float(error)


def fit_free_shape(d):
    """Variable projection: fit an elliptical Gaussian and plane at the same integer center."""
    y, x = np.indices(d.shape)-d.shape[0]//2
    plane = np.column_stack((np.ones(d.size), x.ravel(), y.ravel()))
    def evaluate(params):
        log_x, skew, log_y = params
        first = x*np.exp(-log_x)
        second = (y-skew*first)*np.exp(-log_y)
        profile = np.exp(-0.5*(first**2+second**2)).ravel()
        design = np.column_stack((plane, profile))
        coeff = np.linalg.lstsq(design,d.ravel(),rcond=None)[0]
        return design@coeff-d.ravel(),float(coeff[-1]*profile.sum())
    params = np.array([np.log(3.),0.,np.log(3.)])
    eps = 1e-4
    for _ in range(60):
        residual,flux = evaluate(params)
        jac = np.column_stack([(evaluate(params+step)[0]-evaluate(params-step)[0])/(2*eps)
                               for step in eps*np.eye(3)])
        delta = np.linalg.lstsq(jac,-residual,rcond=None)[0]
        if np.max(np.abs(delta)) < 1e-6:
            return flux
        for exponent in range(20):
            candidate = params + delta*0.5**exponent
            next_residual,_ = evaluate(candidate)
            if np.sum(next_residual**2) < np.sum(residual**2):
                params = candidate
                break
        else:
            raise RuntimeError("free-shape line search failed")
    raise RuntimeError("free-shape least squares exceeded 60 iterations")


def estimate_shape(d):
    y, x = np.indices(d.shape) - d.shape[0]//2
    plane = np.stack((np.ones_like(x), x, y), axis=-1)
    ring = np.maximum(abs(x),abs(y)) >= 20
    background = np.linalg.lstsq(plane[ring], d[ring], rcond=None)[0]
    signal = d - plane @ background
    s = 3.
    g = np.exp(-(x*x+y*y)/(2*s*s))
    g /= g.sum()
    amplitude = np.sum(g*signal)
    xx = g*(x*x/s**4-1/s**2)
    yy = g*(y*y/s**4-1/s**2)
    xy = g*x*y/s**4
    h = np.array([[np.sum(xx*signal),np.sum(xy*signal)],
                  [np.sum(xy*signal),np.sum(yy*signal)]])
    fixed = s*s*np.eye(2)
    cov = fixed
    fallback = True
    if amplitude > 0 and np.linalg.eigvalsh(h)[-1] < 0:
        candidate = -amplitude*np.linalg.inv(h) - fixed
        if np.linalg.eigvalsh(candidate)[0] > 0:
            cov, fallback = candidate, False
    def fit(shape):
        pos = np.stack((x,y), axis=-1)
        profile = np.exp(-0.5*np.einsum("...i,ij,...j->...", pos, np.linalg.inv(shape), pos))
        design = np.column_stack((plane.reshape(-1,3),profile.ravel()/profile.sum()))
        return float(np.linalg.lstsq(design,d.ravel(),rcond=None)[0][-1])
    return fit(fixed),fit(cov),np.sqrt(np.linalg.eigvalsh(cov)).tolist(),fallback


def run(path, publish):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    suite, hashes = read_frames()
    if hashes != config["inputs"]["sha256"]:
        raise ValueError("input hash mismatch")
    details = []
    folder = ROOT/config["output"]["directory"]
    base = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    for sample, (level, spot, source, box, frames), original in zip(
            config["inputs"]["samples"], suite, base["samples"], strict=True):
        key = sample["sample_id"]
        if sample["image"] != source or original["crop_xyxy"] != box or key != original["sample_id"]:
            raise ValueError("sample mismatch")
        d, t = frames["D"], frames["T"]
        u,_ = solve(d)
        u0,_ = solve(d-t)
        saved = ROOT/config["output"]["samples"][key]["smooth"]
        stored = cv2.imdecode(np.fromfile(saved,np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(stored,u.astype(np.float32))
        fractions = {}
        for r in (1,4,8,16,32):
            ap = np.s_[32-r:33+r,32-r:33+r]
            fractions[str(2*r+1)] = float((u-u0)[ap].sum()/t[ap].sum())
        np.testing.assert_allclose(fractions["17"],original["retained_fraction"],rtol=1e-12)
        fixed, estimated, axes, fallback = estimate_shape(d)
        free = fit_free_shape(d)
        meta = json.loads((ROOT/source).with_name("metadata.json").read_text(encoding="utf-8-sig"))
        kernel = meta["config"]["targets"]["items"][spot-1]["kernel"]
        details.append(dict(sample_id=key,level=level,spot=spot,retention_by_side=fractions,
                            width_px=axes,true_width_px=sorted([kernel["sigma_x"],kernel["sigma_y"]]),
                            fallback=fallback,fixed_fit=fixed,estimated_shape_fit=estimated,free_shape_fit=free,
                            free_error=float(abs(free/t.sum()-1)),
                            fixed_error=float(abs(fixed/t.sum()-1)),shape_error=float(abs(estimated/t.sum()-1))))
    groups = {}
    for level in ("提亮","再提亮"):
        group = [r for r in details if r["level"] == level]
        groups[level] = dict(fixed_error=float(np.median([r["fixed_error"] for r in group])),
                             shape_error=float(np.median([r["shape_error"] for r in group])),
                             free_error=float(np.median([r["free_error"] for r in group])),
                             improved_vs_free=sum(r["shape_error"]<r["free_error"] for r in group),
                             fallback_count=sum(r["fallback"] for r in group),
                             improved=sum(r["shape_error"]<r["fixed_error"] for r in group),
                             retention={k:float(np.median([r["retention_by_side"][k] for r in group]))
                                        for k in group[0]["retention_by_side"]})
    record = dict(group_medians=groups,samples=details,solver_oracle_l2_error=check_solver(),
                  entry_point=__spec__.name,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    print(json.dumps(groups,ensure_ascii=False,indent=2))
    if publish:
        config["evaluation"]["post_hoc_shape_check"] = record
        sections = config["reader_report"]["sections"]
        title = "事后探索：曲率估形状，原图估通量"
        body = "已知整数中心，用 s=3 像素的高斯平滑估计局部亮峰协方差，回原图与背景平面联合拟合。" + "。".join(
            f"{k}版本的通量绝对相对误差中位数从固定圆模板的 {v['fixed_error']:.1%} 变为 {v['shape_error']:.1%}，"
            f"逐斑改善 {v['improved']}/5，回退 {v['fallback_count']}/5" for k,v in groups.items()) + "。"
        body += "同图事后试验，方法选择和评价共用数据。孔径边长改为 3 像素时，U 的信号份额中位数分别为 " + "、".join(
            f"{v['retention']['3']:.1%}" for v in groups.values()) + "。完整逐斑结果在配置的 post_hoc_shape_check。"
        body += "看到上述结果后，补入同中心、同背景平面、同为自由椭圆的原域非线性最小二乘对照。其两档通量误差中位数分别为 " + "、".join(
            f"{v['free_error']:.2%}" for v in groups.values()) + "。"
        config["reader_report"]["sections"] = [s for s in sections if s["title"] != title] + [dict(title=title,body=body)]
        from AlgorithmLibrary.Common.archive import _atomic_text
        _atomic_text(path, json.dumps(config,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
        compose(path,ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--publish",action="store_true")
    args = parser.parse_args()
    run(args.config,args.publish)
