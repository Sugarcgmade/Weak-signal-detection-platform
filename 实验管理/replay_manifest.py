"""Record the files and software that determine a replayable numerical run."""

from hashlib import file_digest
from importlib.metadata import version
import os
from pathlib import Path
import platform

import cv2
import numpy as np


SOURCE_ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = {"atol": 1e-10, "rtol": 1e-7}
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
IPI_CODE = ("AlgorithmLibrary/IPI/ipi.py", "AlgorithmLibrary/IPI/run.py")
PCA_CODE = ("AlgorithmLibrary/对matchMatrix的PCA/pca.py",)
EVALUATION_CODE = (
    "评价体系/labelme_annotations.py", "评价体系/scrg_bsf.py", "评价体系/froc.py", "评价体系/froc_detector.py",
)
CODE_BY_METHOD = {
    "IPI": (*IPI_CODE, *EVALUATION_CODE),
    "IPI_image_domain": (*IPI_CODE, *EVALUATION_CODE, "AlgorithmLibrary/IPI/run_pca_components.py"),
    "对matchMatrix的PCA": (*IPI_CODE, *PCA_CODE),
    "PCA双路LRSD_组合实验": (
        *IPI_CODE, *PCA_CODE, *EVALUATION_CODE, "AlgorithmLibrary/PCA双路LRSD_组合实验/decomposition.py",
        "AlgorithmLibrary/PCA双路LRSD_组合实验/evaluation.py", "AlgorithmLibrary/PCA双路LRSD_组合实验/run.py",
    ),
    "联调验证_组合实验": ("AlgorithmLibrary/联调验证_组合实验/run.py",),
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def software_environment() -> dict:
    return {
        "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
        "opencv_distribution": version("opencv-python"), "system": platform.system(), "machine": platform.machine(),
        "variables": {name: os.environ.get(name) for name in THREAD_VARIABLES},
    }


def replay_manifest(method_name: str) -> dict:
    return {
        "code_sha256": {path: sha256_file(SOURCE_ROOT / path) for path in (*CODE_BY_METHOD[method_name], "AlgorithmLibrary/Common/archive.py")},
        "environment": software_environment(),
        "tolerance": TOLERANCE.copy(),
    }
