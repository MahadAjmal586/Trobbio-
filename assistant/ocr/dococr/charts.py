"""Chart recognition: turns each chart PP-StructureV3 finds into a data table with PP-Chart2Table.

PP-StructureV3's own `use_chart_recognition` switch does not work on a 4 GB card:
  * PaddleX ships PP-Chart2Table as float32 weights (2.2 GB) and loads them onto the GPU before converting them to
    bfloat16, so loading alone peaks above 3.7 GB;
  * once loaded, reading a chart needs ~1.45 GB of weights + ~1.2 GB of activations, and the OCR models hold another
    ~1.2 GB, so the two cannot share the card.
So charts are a second pass: the OCR models are released, the weights are used as a float16 copy (1.1 GB on disk,
made once by `prepare_model`), and each chart takes about 2 s on the GPU (about 2 minutes on the CPU). If a chart
still fails, it keeps only its picture and the run carries on.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from .tables import pipe_text_to_rows

log = logging.getLogger(__name__)
MODEL_NAME = "PP-Chart2Table"


def prepare_model(cache_dir: Path | None = None) -> Path:
    """Path of a float16 copy of PP-Chart2Table, created (and the official model downloaded) on first use."""
    from paddlex.inference.utils.official_models import official_models

    # the safetensors build is the one PP-StructureV3 itself uses; downloaded on first use
    src = Path(official_models.get_model_path(MODEL_NAME, model_formats=["safetensors"]))
    dst = (cache_dir or src.parent) / f"{MODEL_NAME}_fp16"
    if (dst / "model.safetensors").exists():
        return dst
    from safetensors.numpy import load_file, save_file

    log.info("Converting %s weights to float16 in %s (one-off)", MODEL_NAME, dst)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp, ignore=shutil.ignore_patterns("model.safetensors"))
    weights = load_file(str(src / "model.safetensors"))
    save_file({k: v.astype(np.float16) for k, v in weights.items()}, str(tmp / "model.safetensors"),
              metadata={"format": "pd"})
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return dst


class ChartReader:
    """Reads charts into rows (first row = header). Load it after releasing the OCR models (see module docstring)."""

    def __init__(self, device: str = "gpu:0", model_dir: str | None = None):
        from paddlex import create_model

        self.device = device
        if model_dir is None and device.startswith("gpu"):
            model_dir = str(prepare_model())
        self.model = create_model(MODEL_NAME, model_dir=model_dir, device=device)

    def read(self, image: np.ndarray) -> list[list[str]] | None:
        """BGR crop of a chart -> rows, or None if the model could not read it. The OCR models' cached (unused) GPU
        memory is released first, since on 4 GB the chart model needs it for its activations."""
        out = None
        for attempt in (1, 2):
            _free_gpu_cache()
            try:
                out = list(self.model.predict({"image": image}))
                break
            except Exception as e:  # GPU out of memory, odd image ...: keep the picture, lose only the data
                if attempt == 2 or "memory" not in str(e).lower():
                    msg = next((l for l in str(e).splitlines() if "Error" in l), str(e)[:200])
                    log.warning("chart not read: %s", msg.strip()[:200])
                    _free_gpu_cache()
                    return None
        rows = pipe_text_to_rows(out[0].get("result", "") if out else "")
        return rows if len(rows) >= 2 and max(map(len, rows)) >= 2 else None


def _free_gpu_cache() -> None:
    try:
        import paddle

        paddle.device.cuda.empty_cache()
    except Exception:
        pass
