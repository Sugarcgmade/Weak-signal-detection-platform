"""Calibrate linear flux estimators and test held-out spot families."""
import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from shutil import rmtree

import cv2
import numpy as np

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish, prepare_archive,
    TEMPLATE_DIR, archive_path, render_report, sample_folder, validate_outputs,
)
from .hessian_shape_check import estimate_shape
from .hessian_study import ROOT, METHOD, image_pair


TRAIN = ("gaussian", "flat_top", "double_lobe")
HOLD = ("ring", "comet", "moffat")
FLUX = (1000, 3000)
RADII = (3, 5, 7, 9, 12, 16)
SCALES = (1.5, 2.5, 4., 6., 9.)
Y, X = np.indices((65, 65), dtype=float)-32
R2 = X**2+Y**2
SKY = (R2 >= 21**2) & (R2 <= 31**2)
POLY = np.stack((np.ones_like(X), X/32, Y/32, X**2/1024, X*Y/1024, Y**2/1024),axis=-1)
SKY_INV = np.linalg.pinv(POLY[SKY])
NAMES = {"fixed":"校准固定孔径", "grow":"区域膨胀积分", "center":"中心曲率椭圆", "ap":"多孔径",
         "log":"多尺度二阶", "both":"孔径与二阶联合", "oracle":"真形状参考"}
FAMILY_NAMES = dict(zip(TRAIN+HOLD,("高斯","平顶","双瓣","环形","彗尾","Moffat 长翼")))


def compensated(kernel):
    """Subtract the polynomial background estimated only in the sky annulus."""
    w = kernel.copy()
    w[SKY] -= (kernel.ravel() @ POLY.reshape(-1,6)) @ SKY_INV
    return w.ravel()


def weights():
    apertures = np.stack([compensated((R2<=r*r).astype(float)) for r in RADII])
    derivatives = np.stack([compensated((2-R2/s**2)*np.exp(-0.5*R2/s**2)) for s in SCALES])
    return apertures, derivatives


def unit_profile(kernel, family, rng):
    # Radii describe different physical quantities across families; their ranges overlap in size.
    sx = rng.uniform(2,5)
    sy = sx*rng.uniform(.55,1.)
    theta = rng.uniform(0,180)
    dx,dy = rng.uniform(-2,2,size=2)
    params = dict(type=family,sigma_x=sx,sigma_y=sy,angle_deg=theta)
    arr = kernel(65,65,32+dx,32+dy,SimpleNamespace(**params)).astype(float)
    if arr.shape != X.shape or np.any(arr<0) or not np.all(np.isfinite(arr)) or arr.sum()<=0:
        raise ValueError(params)
    return arr/arr.sum(),dict(**params,dx=dx,dy=dy)


def risks(basis, shapes, blank=None):
    """Expected squared relative flux error for Poisson signal, 30e sky and 2e read noise."""
    quad, linear = [], []
    for group in shapes:
        responses = group@basis.T
        mean_shape = group.mean(axis=0)
        var = mean_shape*np.mean([1/f for f in FLUX])
        sky_cov = 34*(basis@basis.T) if blank is None else (blank@basis.T).T@(blank@basis.T)/len(blank)
        quad.append(responses.T@responses/len(group)+(basis*var)@basis.T + sky_cov*np.mean([1/f**2 for f in FLUX]))
        linear.append(responses.mean(axis=0))
    return np.array(quad),np.array(linear)


def minimax(kernels, shapes, blank=None):
    # Orthonormalize to keep near-collinear apertures and derivative kernels well conditioned.
    _,sv,v = np.linalg.svd(kernels,full_matrices=False)
    basis = v[sv>sv[0]*1e-10]
    a,b = risks(basis,shapes,blank)
    pi = np.full(len(a),1/len(a))
    def solve_for(p):
        z = np.linalg.solve(np.einsum("g,gij->ij",p,a),p@b)
        risk = np.einsum("i,gij,j->g",z,a,z)-2*(b@z)+1
        return z,risk
    for _ in range(2000):
        z,risk = solve_for(pi)
        best, worst = int(np.argmin(np.where(pi>1e-12,risk,np.inf))),int(risk.argmax())
        gap = risk.max()-pi@risk
        if gap < 1e-8:
            break
        direction = np.eye(len(a))[worst]-np.eye(len(a))[best]
        lo,hi = 0.,pi[best]
        for _ in range(32):
            mid = (lo+hi)/2
            _,r = solve_for(pi+mid*direction)
            if direction@r > 0:
                lo = mid
            else:
                hi = mid
        pi += ((lo+hi)/2)*direction
    z,risk = solve_for(pi)
    gap = float(risk.max()-pi@risk)
    if gap>1e-7:
        raise RuntimeError(f"minimax certificate {gap}")
    return z@basis,dict(squared_risk_by_training_family=risk.tolist(),dual_weights=pi.tolist(),absolute_gap=gap)


def grown_flux(clean):
    # Data-driven area. Grow a central connected seed until its integrated flux stabilizes.
    smooth = cv2.GaussianBlur(clean,(0,0),2.)
    peak = np.unravel_index(np.argmax(np.where(R2<=10**2,smooth,-np.inf)),smooth.shape)
    _,labels = cv2.connectedComponents(np.uint8((smooth>=max(0.,.25*smooth[peak])) & (R2<=17**2)))
    seed = labels[peak]
    if seed == 0:
        return float(clean[R2<=3**2].sum())
    mask = labels==seed
    flux = clean[mask].sum()
    for _ in range(12):
        expanded = (cv2.dilate(np.uint8(mask),np.ones((3,3),np.uint8))>0) & (R2<=20**2)
        new_flux = clean[expanded].sum()
        if new_flux-flux <= .05*max(flux,0):
            return float(new_flux)
        mask,flux = expanded,new_flux
    return float(flux)


def summary(rows):
    def metrics(arr):
        return dict(rrmse=float(np.sqrt(np.mean(arr**2))),median_abs=float(np.median(abs(arr))),
                    p90_abs=float(np.quantile(abs(arr),.9)),bias=float(np.mean(arr)))
    def describe(group):
        return {m:metrics(np.array([r["estimate"][m]/r["flux"]-1 for r in group])) for m in group[0]["estimate"]}
    stats = {family:describe([r for r in rows if r["family"]==family]) for family in TRAIN+HOLD}
    held = [r for r in rows if r["family"] in HOLD]
    for g in ("all","quadratic","stress"):
        group = [r for r in held if g=="all" or r["background"]==g]
        stats["held_"+g] = describe(group)
    # Resample independent trial indices as clusters across all paired conditions.
    cases = [[r for r in held if r["trial"]==k] for k in range(32)]
    mse = {m:np.array([np.mean([(r["estimate"][m]/r["flux"]-1)**2 for r in group])
                       for group in cases]) for m in ("both","ap","fixed","log")}
    idx = np.random.default_rng(741030).integers(0,32,size=(4000,32))
    ci = {}
    for m in ("ap","fixed","log"):
        delta = np.sqrt(mse["both"][idx].mean(axis=1))-np.sqrt(mse[m][idx].mean(axis=1))
        ci[m] = np.quantile(delta,[.025,.975]).tolist()
    if "blank_ap" in held[0]["estimate"]:
        for m in ("blank_ap","blank_log","blank_both"):
            mse[m] = np.array([np.mean([(r["estimate"][m]/r["flux"]-1)**2 for r in c]) for c in cases])
        for m,other in (("blank_ap","ap"),("blank_both","blank_ap"),("blank_both","both")):
            delta=np.sqrt(mse[m][idx].mean(axis=1))-np.sqrt(mse[other][idx].mean(axis=1))
            ci[f"{m}-{other}"]=np.quantile(delta,[.025,.975]).tolist()
    return stats,ci


def background(rng, stress, varied):
    sky=30+.07*X-.04*Y+.002*R2+.001*X*Y
    if stress:
        phase=rng.uniform(-np.pi,np.pi)
        kx,ky=.14,-.07
        if varied:
            k=rng.uniform(.08,.20)
            angle=rng.uniform(0,np.pi)
            kx,ky=k*np.cos(angle),k*np.sin(angle)
        sky=sky+2.5*np.cos(kx*X+ky*Y+phase)
    return sky


def observe(sky,t,rng,stress):
    d=rng.poisson(sky+t)+rng.normal(0,2,X.shape)
    if stress:
        d+=(rng.random(X.shape)<.001)*65
    return d


def benchmark(kernel,validation=False):
    train = []
    for j,family in enumerate(TRAIN):
        rng=np.random.default_rng(82010+j)
        train.append(np.stack([unit_profile(kernel,family,rng)[0].ravel() for _ in range(48)]))
    ap,log = weights()
    filters,cert = {},{}
    for name,k in (("ap",ap),("log",log),("both",np.vstack((ap,log)))):
        filters[name],cert[name] = minimax(k,train)
    if validation:
        blanks=[]
        for i in range(128):
            rng=np.random.default_rng(581130+i)
            stress=i%2
            blanks.append(observe(background(rng,stress,True),0,rng,stress).ravel())
        for name,k in (("blank_ap",ap),("blank_log",log),("blank_both",np.vstack((ap,log)))):
            filters[name],cert[name]=minimax(k,train,np.array(blanks))
    qa,ba=risks(ap,train)
    fixed_risk=np.diagonal(qa,axis1=1,axis2=2)-2*ba+1
    index=int(np.argmin(fixed_risk.max(axis=0)))
    filters["fixed"]=ap[index]
    cert["fixed_radius"]=RADII[index]
    if max(np.max(abs(w@POLY.reshape(-1,6))) for w in filters.values())>1e-7:
        raise ValueError("background compensation failed")
    rows,examples=[],{}
    for j,family in enumerate(TRAIN+HOLD):
        for trial in range(32):
            geo_seed=111300+trial+10000*int(validation)
            profile,geom=unit_profile(kernel,family,np.random.default_rng(geo_seed))
            for level,f in enumerate(FLUX):
                for bg_no,bg_name in enumerate(("quadratic","stress")):
                    seed=291400+trial*100+j*10+level*2+bg_no+10000*int(validation)
                    rng=np.random.default_rng(seed)
                    sky=background(rng,bg_no,validation)
                    t=f*profile
                    d=observe(sky,t,rng,bg_no)
                    clean=d-POLY@(SKY_INV@d[SKY])
                    est={m:float(w@d.ravel()) for m,w in filters.items()}
                    est["grow"]=grown_flux(clean)
                    _,est["center"],_,fallback=estimate_shape(d)
                    # Same quadratic background design, oracle knows the actual source shape and offset.
                    oracle_w=profile.ravel()/np.sum(profile**2)
                    calibrated=compensated(oracle_w.reshape(X.shape))
                    est["oracle"]=float((calibrated@d.ravel())/(calibrated@profile.ravel()))
                    rows.append(dict(family=family,trial=trial,flux=f,background=bg_name,
                                     geometry_seed=geo_seed,noise_seed=seed,geometry=geom,
                                     center_fallback=fallback,estimate=est))
                    if trial==0 and level==0 and bg_no==0:
                        examples[family]=(d,sky,t,d-sky-t)
    stats,ci=summary(rows)
    return rows,examples,cert,stats,ci,filters


def publish(kernel_file,experiment_id,question=None):
    if not re.fullmatch(r"EXP_[0-9]{4}",experiment_id):
        raise ValueError("需要 EXP_ 和四位数字")
    spec=importlib.util.spec_from_file_location("spot_generator_kernel",kernel_file)
    kernel=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    parent=ROOT/"输出与评价"/METHOD
    purpose,label="形状留出的多尺度测光","六类光斑"
    folder=archive_path(parent/experiment_id,purpose,label, question)
    cfg_path=ROOT/"实验管理"/f"{METHOD}_{experiment_id}.yaml"
    if cfg_path.exists() or any(parent.glob(experiment_id+"_*")):
        raise FileExistsError(experiment_id)
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    records={}
    for batch in ("initial","independent"):
        rows,examples,cert,stats,ci,filters=benchmark(kernel.spot_kernel,batch=="independent")
        records[batch]=dict(trials=rows,statistics=stats,paired_ci=ci,calibration=cert,
            filter_sha256={name:hashlib.sha256(w.tobytes()).hexdigest() for name,w in filters.items()})
    rel=folder.relative_to(ROOT).as_posix()
    report_name=f"{experiment_id}_{label}_6张.md"
    output=dict(directory=rel,report=f"{rel}/{report_name}",numerical_record=f"{rel}/run.json",samples={})
    stage=folder.parent/f".{experiment_id}-{uuid4().hex}"
    stage.mkdir(parents=True)
    try:
        inputs=[]
        for i,(family,imgs) in enumerate(examples.items(),1):
            key=f"{i:03d}"
            sub=sample_folder(stage,key)
            output["samples"][key]={}
            for role,name,img,lo,hi in zip(("original","background_truth","spot_truth","noise_truth"),
                    ("D_观测","B_背景真值","T_光斑真值","N_噪声实现"),imgs,(10,10,0,-20),(100,100,60,20),strict=True):
                path=sub/(name+".tif")
                image_pair(stage/path,img,lo,hi)
                output["samples"][key][role]=f"{rel}/{path.as_posix()}"
            inputs.append(dict(sample_id=key,name=FAMILY_NAMES[family],
                image=output["samples"][key]["original"],settings=dict(batch="independent",trial=0,family=family,
                background="quadratic",flux=1000),annotations=None))
        # Each group has 128 test scenes. The gallery contains one illustrative draw from each.
        def pct(batch,group,m):
            return f"{records[batch]['statistics'][group][m]['rrmse']:.2%}"
        conclusions=(f"首轮未见形状的相对 RMSE 为多孔径 {pct('initial','held_all','ap')}，"
            f"联合二阶读数 {pct('initial','held_all','both')}。独立复验的未见形状中，"
            f"多孔径从名义噪声校准的 {pct('independent','held_all','ap')} 变为空白校准的 "
            f"{pct('independent','held_all','blank_ap')}，空白校准后联合二阶为 "
            f"{pct('independent','held_all','blank_both')}。")
        def comparison(bk, methods):
            names={**NAMES,"blank_ap":"空白标定多孔径","blank_log":"空白标定二阶","blank_both":"空白标定联合"}
            lines=["","| 方法 | 两种背景 | 平滑背景 | 起伏及热像元 | 绝对相对误差 P90（合并） |",
                   "| --- | ---: | ---: | ---: | ---: |"]
            for m in methods:
                v=records[bk]["statistics"]
                lines.append(f"| {names[m]} | {v['held_all'][m]['rrmse']:.2%} | {v['held_quadratic'][m]['rrmse']:.2%} | "
                             f"{v['held_stress'][m]['rrmse']:.2%} | {v['held_all'][m]['p90_abs']:.2%} |")
            return "\n".join(lines)
        sections=[dict(title="首轮留出测试",body="各形状、两档光量、两类背景等权。"+comparison("initial",NAMES)),
                  dict(title="空白校准的独立复验",body="重新抽取几何、噪声与背景纹理，成对比较同一帧。"+
                       comparison("independent",["grow","ap","both","blank_ap","blank_log","blank_both","oracle"])),
                  dict(title="区间",body="按32个几何试次成组重采样4000次。"+
                      "。".join(f"{a} 减 {b} 的相对 RMSE 差为 [{100*records[batch]['paired_ci'][k][0]:.2f}, "
                           f"{100*records[batch]['paired_ci'][k][1]:.2f}] 个百分点" for a,b,batch,k in
                           [("首轮联合","首轮多孔径","initial","ap"),("空白多孔径","名义多孔径","independent","blank_ap-ap"),
                            ("空白联合","空白多孔径","independent","blank_both-blank_ap")])+"。区间只覆盖模拟试次的不确定性。"),
                  dict(title="图和模型",body="代表图均来自复验的平滑背景、1000 光电子、几何试次 0。"
                       "D/B 用 [10,100]，T 用 [0,60]，N 用 [−20,20]，单位为电子。表中按族合并复验的 128 个观测。"
                       "背景区拟合二次曲面。区域膨胀是参考 ProFound 自行实现的增长曲线对照。"
                       "中心曲率沿用上一轮的平面背景估计。真形状参考使用真值模板与实际偏心。")]
        cols=[]
        for m,title in (("ap","名义多孔径"),("blank_ap","空白多孔径"),("blank_both","空白联合")):
            cols.append(dict(title=title+"相对 RMSE",reason="每种形状的独立复验含128个观测，统计净通量误差",
                values={f"{i:03d}":pct("independent",f,m) for i,f in enumerate(TRAIN+HOLD,1)}))
        (stage/"run.json").write_text(json.dumps(records,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")
        config=dict(experiment_id=experiment_id,purpose=purpose,sample_short_name=label,
            inputs=dict(samples=inputs,training_families=TRAIN,held_out_families=HOLD),
            method=dict(version="1.0",entry_point=__spec__.name,external_kernel=str(kernel_file.resolve()),
                sha256={str(p):digest(p) for p in (kernel_file.resolve(),Path(__file__),Path(__file__).with_name("hessian_shape_check.py"))},
                numpy=np.__version__,opencv=cv2.__version__,parameters=dict(apertures_px=RADII,log_scales_px=SCALES,
                    calibration_per_family=48,calibration_seed="82010 + training family index",flux_e=FLUX,
                    frame_side=65,background_annulus_px=[21,31],read_noise_e=2,hot_fraction=.001,hot_offset_e=65,
                    trial_count=32,independent_blank_count=128,blank_seeds=[581130,581257],
                    initial_geometry_seed=111300,validation_geometry_seed=121300,
                    sx_px=[2,5],sy_relative=[.55,1],offset_per_axis_px=[-2,2],angle_deg=[0,180],
                    varied_texture_frequency_rad_px=[.08,.20],texture_amplitude_e=2.5,
                    notes="完整生成公式、拟合参数、噪声种子规则见入口源码；逐帧实参见 run.json。")),
            output=output,evaluation=dict(version="local flux study v1",metrics=["通量相对误差"],
                settings="相对 RMSE 等于 sqrt(mean((Fhat/F−1)^2))，净通量为整帧期望光电子。",report_columns=cols),
            reader_report=dict(kind="comparison",primary_section="空白校准的独立复验",summary=conclusions,confirmed="两批各768次带噪观测，"
                "每批384次来自校准中未见的三种形状。形状未知时仅凭中心曲率难以确定总通量。",
                uncertain="边界仅在规定亮度、近似中心与背景族内成立。真实素材与扣背景误差仍需测量。",sections=sections))
        prepare_archive(stage, config, cfg_path)
        (stage/report_name).write_text(render_report(stage,config,cfg_path,TEMPLATE_DIR),encoding="utf-8")
        validate_outputs(stage,output)
        with cfg_path.open("x",encoding="utf-8") as f:
            try:
                json.dump(config,f,indent=2,ensure_ascii=False,allow_nan=False)
                f.flush()
                stage.rename(folder)
            except BaseException:
                f.close()
                cfg_path.unlink(missing_ok=True)
                raise
        refresh_after_publish(ROOT)
        print(conclusions)
        for name,rec in records.items():
            for group in ["held_all","held_quadratic","held_stress","ring","comet","moffat"]:
                print(name,group,{m:round(v["rrmse"],4) for m,v in rec["statistics"][group].items()})
            print(name,rec["paired_ci"])
    finally:
        if stage.exists():
            rmtree(stage)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id",required=True)
    parser.add_argument("--kernel",type=Path,default=ROOT.parent/"Weak-Light-Scene-Generator"/"源代码"/"弱光场景生成器"/"kernel.py")
    args=parser.parse_args()
    publish(args.kernel,args.experiment_id,args.question)
