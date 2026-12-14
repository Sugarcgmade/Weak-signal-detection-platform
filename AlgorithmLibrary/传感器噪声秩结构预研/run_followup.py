"""Run a registered follow-up study and publish the sample and numerical evidence."""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

from AlgorithmLibrary.Common.archive import (
    refresh_after_publish, prepare_archive,
    TEMPLATE_DIR, archive_path, render_report, validate_outputs,
)
from .followup_report import flat_report, halo_report
from .run import HERE, ROOT, digest, project_path


STUDIES = {
    "halo": {"purpose": "比较光晕与同伴坏点校正", "sample": "单帧弱光斑", "module": "halo_experiment",
             "params": "halo_parameters.yaml", "report": halo_report,
             "response": "fusion", "response_name": "光晕与同伴联合校正"},
    "flat": {"purpose": "比较等光量平场标定", "sample": "模拟传感器", "module": "flat_field_experiment",
             "params": "flat_field_parameters.yaml", "report": flat_report,
             "response": "shrink", "response_name": "逐像元回归加收缩"},
}


def make_config(study, spec, experiment_id, staging, output, settings, record):
    prefix = project_path(output)
    inputs, files = [], {}
    for sample in record["samples"]:
        sid = sample["sample_id"]
        for relative in sample["files"].values():
            path = (staging / relative).resolve()
            if not path.is_relative_to((staging / f"样本_{sid}").resolve()) or not path.is_file():
                raise ValueError(f"样本 {sid} 未能定位文件 {relative}")
        inputs.append({
            "sample_id": sid, "name": sample["name"], "source_type": "Synthetic",
            "dataset": spec["sample"], "image": f"{prefix}/{sample['image']}",
            "annotations": f"{prefix}/{sample['annotation']}" if sample.get("annotation") else None,
            "settings": {key: sample[key] for key in ("seed", "condition", "group", "preview_ranges")},
        })
        files[sid] = {role: f"{prefix}/{path}" for role, path in sample["files"].items()}
    report_name = f"{experiment_id}_{spec['sample']}_{len(inputs)}张.md"
    sources = [HERE / name for name in ("run.py", "run_followup.py", "followup_report.py", "experiment.py",
                                        spec["module"] + ".py", spec["params"])]
    sources += [ROOT / "AlgorithmLibrary" / "Common" / "archive.py",
                ROOT / "AlgorithmLibrary" / "IPI" / "run_pca_components.py", ROOT / "评价体系" / "scrg_bsf.py"]
    if study == "halo":
        evaluation_settings = settings["parameters"]["evaluation"]
    else:
        evaluation_settings = {
            "inner_scale": 1.5, "outer_scale": 4.0, "photometry": settings["parameters"]["science"],
            "paired_uncertainty": settings["parameters"]["uncertainty"],
        }
    return {
        "experiment_id": experiment_id, "purpose": spec["purpose"], "sample_short_name": spec["sample"],
        "method": {
            "directory": project_path(HERE), "version": settings["method_version"],
            "entry_point": f"AlgorithmLibrary.{HERE.name}.run_followup", "study": study,
            "parameters": settings["parameters"], "source_sha256": {project_path(p): digest(p) for p in sources},
            "software": {"python": sys.version.split()[0], **record["software"]},
        },
        "inputs": {"samples": inputs, "independent_simulation_seeds": [t["seed"] for t in record["trials"]],
                   "source": "预先固定参数在线合成，各方法使用配对观测。代表样本存为原始浮点 TIFF。"},
        "output": {
            "directory": prefix, "report": f"{prefix}/{report_name}", "samples": files,
            "numerical_record": f"{prefix}/run.json", "numerical_record_sha256": digest(staging / "run.json"),
            "previews": [f"{prefix}/{p.relative_to(staging).as_posix()}" for p in sorted(staging.rglob("*.png"))],
        },
        "evaluation": {
            "version": "scrg-bsf-v1.1", "metrics": ["SCRG", "BSF"],
            "settings": evaluation_settings,
            "report_response": {"key": "response_" + spec["response"], "label": spec["response_name"]},
        },
        "reader_report": spec["report"](record),
    }


def run(study: str, experiment_id: str, question: str | None = None) -> Path:
    if not re.fullmatch(r"EXP_\d{4}", experiment_id):
        raise ValueError("实验编号须为 EXP_ 加四位数字。")
    spec = STUDIES[study]
    base = ROOT / "输出与评价" / HERE.name
    output = archive_path(base / experiment_id, spec["purpose"], spec["sample"], question)
    config_path = ROOT / "实验管理" / f"{HERE.name}_{experiment_id}.yaml"
    if config_path.exists() or (base / experiment_id).exists() or any(base.glob(f"{experiment_id}_*")):
        raise FileExistsError(f"{experiment_id} 已归档，请使用新编号。")

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if study == "halo":
        from .halo_experiment import run_experiment
    else:
        from .flat_field_experiment import run_experiment
    settings = json.loads((HERE / spec["params"]).read_text(encoding="utf-8-sig"))
    staging = (output.parent / f".{experiment_id}-{uuid4().hex}").resolve()
    if staging.parent != output.parent.resolve():
        raise ValueError("暂存目录须位于本方案归档目录。")
    staging.mkdir(parents=True)
    try:
        run_experiment(settings["parameters"], staging)
        record = json.loads((staging / "run.json").read_text(encoding="utf-8-sig"))
        config = make_config(study, spec, experiment_id, staging, output, settings, record)
        report = staging / Path(config["output"]["report"]).name
        prepare_archive(staging, config, config_path)
        report.write_text(render_report(staging, config, config_path, TEMPLATE_DIR), encoding="utf-8")
        validate_outputs(staging, config["output"])
        payload = json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        guard = config_path.open("x", encoding="utf-8")
        try:
            with guard:
                guard.write(payload)
            staging.rename(output)
        except BaseException:
            config_path.unlink(missing_ok=True)
            raise
    finally:
        if staging.exists():
            rmtree(staging)
    refresh_after_publish(ROOT)
    return output / report.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--question", help="已有研究问题短题，临时想法也可复用。省略时归入随手试验。")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    print(run(args.study, args.experiment_id, args.question))
