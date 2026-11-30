"""Lets PaddleX 3.7 load its chart model (PP-Chart2Table) on PaddlePaddle 3.0.

PaddleX imports the code of all its document-VLM models at once. One of them, PaddleOCR-VL, needs fused GPU ops that
only exist from Paddle 3.1 on (fused_rms_norm_ext, cal_aux_loss, ...), so the import fails and takes the chart model
down with it, although PP-Chart2Table (a GOT-OCR model) needs none of them. We never use PaddleOCR-VL, so its module
is replaced by a stub before PaddleX imports it. Call patch_paddlex() before creating the pipeline.
"""
import sys
import types

_VL_MODULE = "paddlex.inference.models.doc_vlm.modeling.paddleocr_vl"


class _PaddleOCRVLUnavailable:
    def __init__(self, *_args, **_kwargs):
        raise RuntimeError("PaddleOCR-VL needs PaddlePaddle >= 3.1; this install only supports PP-Chart2Table")

    from_pretrained = classmethod(__init__)


def patch_paddlex() -> None:
    import paddle.incubate.nn.functional as F

    if hasattr(F, "fused_rms_norm_ext") or _VL_MODULE in sys.modules:  # Paddle >= 3.1: nothing to do
        return
    stub = types.ModuleType(_VL_MODULE)
    stub.PaddleOCRVLForConditionalGeneration = _PaddleOCRVLUnavailable
    sys.modules[_VL_MODULE] = stub
