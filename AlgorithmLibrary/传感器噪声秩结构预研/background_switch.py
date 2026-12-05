"""Post-hoc validation of background-conditioned photometry on fresh simulations."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np
from AlgorithmLibrary.Common.archive import _atomic_text, compose
from .morphology_flux import (
    FLUX, HOLD, POLY, ROOT, SKY, SKY_INV, TRAIN, X, Y, background, benchmark,
    grown_flux, observe, unit_profile,
)


METHODS=("grow","ap","both","blank_ap","blank_both")
LABELS=dict(grow="区域膨胀",ap="多孔径",both="联合",blank_ap="空白标定多孔径",blank_both="空白标定联合")


def sky_bank():
    """Paired sine/cosine modes orthogonal to the local quadratic sky."""
    xy=POLY[SKY]
    pairs=[]
    for k in (.10,.15,.20):
        for theta in np.arange(8)*np.pi/8:
            phase=k*(np.cos(theta)*X[SKY]+np.sin(theta)*Y[SKY])
            wave=np.column_stack((np.cos(phase),np.sin(phase)))
            wave-=xy@(SKY_INV@wave)
            pairs.append(np.linalg.qr(wave)[0].T)
    return np.vstack(pairs)


def draw(kernel,filters,bank,families,n,base):
    rows=[]
    for j,family in enumerate(families):
        for trial in range(n):
            geo_seed=base+trial
            p,params=unit_profile(kernel,family,np.random.default_rng(geo_seed))
            for idx,f in enumerate(FLUX):
                for stress in (0,1):
                    noise_seed=base+3000+j*500+trial*5+idx*2+stress
                    rng=np.random.default_rng(noise_seed)
                    b=background(rng,stress,True)
                    d=observe(b,p*f,rng,stress)
                    clean=d-POLY@(SKY_INV@d[SKY])
                    ring=clean[SKY]
                    mad=max(1e-8,1.4826*np.median(abs(ring-np.median(ring))))
                    coeff=(bank@np.clip(ring/mad,-4,4)).reshape(-1,2)
                    score=float(np.sqrt(np.max(np.sum(coeff**2,axis=1))))
                    est={m:float(filters[m]@d.ravel()) for m in METHODS if m!="grow"}
                    est["grow"]=grown_flux(clean)
                    rows.append(dict(family=family,trial=trial,flux=f,stress=stress,geometry_seed=geo_seed,
                        noise_seed=noise_seed,geometry=params,score=score,estimate=est))
    return rows


def fit_rule(rows,methods=METHODS):
    score=np.array([r["score"] for r in rows])
    loss=np.array([[(r["estimate"][m]/r["flux"]-1)**2 for m in methods] for r in rows])
    single=int(loss.mean(axis=0).argmin())
    best=float(loss[:,single].mean())
    rule=dict(threshold=None,low=methods[single],high=methods[single],fixed=methods[single])
    for threshold in np.quantile(score,np.arange(1,10)/10):
        low=score<=threshold
        left,right=loss[low].mean(axis=0).argmin(),loss[~low].mean(axis=0).argmin()
        risk=(loss[low,left].sum()+loss[~low,right].sum())/len(rows)
        if risk<best:
            best=risk
            rule.update(threshold=float(threshold),low=methods[left],high=methods[right])
    return rule


def evaluate(rows,rule,ablation):
    for r in rows:
        high=rule["threshold"] is not None and r["score"]>rule["threshold"]
        r["selected"]=rule["high" if high else "low"]
        r["estimate"]["switch"]=r["estimate"][r["selected"]]
        high_ap=ablation["threshold"] is not None and r["score"]>ablation["threshold"]
        r["estimate"]["switch_ap"]=r["estimate"][ablation["high" if high_ap else "low"]]
    def risk(group,method):
        return float(np.mean([(r["estimate"][method]/r["flux"]-1)**2 for r in group]))
    groups={"all":rows,**{family:[r for r in rows if r["family"]==family] for family in HOLD},
            **{k:[r for r in rows if r["stress"]==i] for i,k in enumerate(("quadratic","stress"))}}
    stats={g:{m:np.sqrt(risk(data,m)) for m in (*METHODS,"switch","switch_ap")} for g,data in groups.items()}
    fixed=rule["fixed"]
    paired=np.array([[risk([r for r in rows if r["trial"]==i],m) for m in ("switch",fixed,"switch_ap")] for i in range(64)])
    ix=np.random.default_rng(710301).integers(0,64,size=(4000,64))
    boot=np.sqrt(paired[ix].mean(axis=1))
    return stats,*[np.quantile(boot[:,0]-boot[:,j],[.025,.975]).tolist() for j in (1,2)]


def run(config_path,publish):
    cfg=json.loads(config_path.read_text(encoding="utf-8"))
    path=Path(cfg["method"]["external_kernel"])
    if sha256(path.read_bytes()).hexdigest()!=cfg["method"]["sha256"][str(path)]:
        raise ValueError("generator changed since calibration")
    spec=importlib.util.spec_from_file_location("spot_generator_kernel",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    *_,filters=benchmark(module.spot_kernel,True)
    bank=sky_bank()
    training=draw(module.spot_kernel,filters,bank,TRAIN,32,164000)
    rule=fit_rule(training)
    ablation=fit_rule(training,("grow","ap","blank_ap"))
    test=draw(module.spot_kernel,filters,bank,HOLD,64,184000)
    stats,ci,ci_ablation=evaluate(test,rule,ablation)
    print(json.dumps(dict(rule=rule,stats=stats,ci=ci,ablation=ablation,ci_ablation=ci_ablation),indent=2))
    if publish:
        folder=ROOT/cfg["output"]["directory"]
        destination=folder/"背景选择器复验.json"
        record=dict(rule=rule,stats=stats,ci=ci,ablation=ablation,ci_ablation=ci_ablation,calibration=training,held_out=test,
                    source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        title="第三批 · 只看外围背景选择测光器"
        threshold=rule["threshold"]
        selection=(f"得分阈值 {threshold:.3f}，低分用{LABELS[rule['low']]}，高分用{LABELS[rule['high']]}。"
                   if threshold is not None else f"校准选择始终使用{LABELS[rule['fixed']]}。")
        body=("将外围环带的二次背景扣除并稳健限幅，测量多个方向的正弦和余弦在剩余背景中的最大标准化响应。"
              "三种训练形状的 384 个新样本确定选择规则。"+selection+
              f"独立的 768 个未见形状样本上，校准选出的最佳单法（{LABELS[rule['fixed']]}）为 "
              f"{stats['all'][rule['fixed']]:.2%}，背景选择器为 {stats['all']['switch']:.2%}。选择器减固定法的"
              f"配对 95% 区间为 [{100*ci[0]:.2f}, {100*ci[1]:.2f}] 个百分点。"
              "分形状及逐帧选择见[补充数值记录](背景选择器复验.json)。")
        body+=(f"事后移除所有二阶读数，在同一训练集重选阈值与方法，未见形状的相对 RMSE 为 "
               f"{stats['all']['switch_ap']:.2%}。完整选择器减此对照的区间为 "
               f"[{100*ci_ablation[0]:.2f}, {100*ci_ablation[1]:.2f}] 个百分点。")
        cfg["reader_report"]["sections"]=[s for s in cfg["reader_report"]["sections"] if s["title"]!=title]
        cfg["reader_report"]["sections"].append(dict(title=title,body=body))
        original_summary=cfg["reader_report"]["summary"].split("第三批实测")[0]
        cfg["reader_report"]["summary"]=(original_summary+f"第三批实测中，按外围背景选择权重的相对 RMSE 为 "
            f"{stats['all']['switch']:.2%}，校准集选出的最佳固定法为 {stats['all'][rule['fixed']]:.2%}。")
        cfg["output"]["background_selector"]=destination.relative_to(ROOT).as_posix()
        cfg["evaluation"]["selector"]=dict(rule=rule,relative_rmse=stats,paired_ci=ci,ablation=ablation,
            ci_ablation=ci_ablation,training_geometry_seed=164000,
            test_geometry_seed=184000,entry_point=__spec__.name,source_sha256=record["source_sha256"])
        _atomic_text(destination,json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(",",":")))
        _atomic_text(config_path,json.dumps(cfg,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
        compose(config_path,ROOT)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--publish",action="store_true")
    args=parser.parse_args()
    run(args.config,args.publish)
