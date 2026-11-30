"""Shares the GPU fairly with other users of the card while training runs (started by run_vits_finetuning.py).

Rule (user's decision, 25 Nov 2026):
  * the card is ours alone        -> training may use up to HIGH  = 90 % of the card
  * other programs use > OTHER_GB -> training is held to         LOW   = 60 % of the card
    (2 GB)                           and gives its cached memory back at once
  * the other load is gone again  -> back to 90 % (after UP_AFTER_S seconds without it)
  * never below 60 %.
The share is a ceiling on PyTorch's allocator (torch.cuda.set_per_process_memory_fraction), changed live from a
background thread, so switching needs no restart and loses no training steps. WSL cannot list GPU memory per
process, so "other programs" = memory used on the card minus our own (allocator reserve + CUDA context).

Settings (environment): TROBBIO_GPU_HIGH, TROBBIO_GPU_LOW, TROBBIO_GPU_OTHER_GB, TROBBIO_GPU_CTX_GB,
TROBBIO_GPU_STATUS (JSON file with the current state, rewritten every poll).
"""
from __future__ import annotations

import json
import os
import threading
import time

import torch

GB = 1024**3
HIGH = float(os.environ.get("TROBBIO_GPU_HIGH", 0.90))
LOW = max(float(os.environ.get("TROBBIO_GPU_LOW", 0.60)), 0.60)  # never below 60 %
OTHER_GB = float(os.environ.get("TROBBIO_GPU_OTHER_GB", 2.0))
CTX_GB = float(os.environ.get("TROBBIO_GPU_CTX_GB", 1.1))  # CUDA context + cuDNN/cuBLAS, outside the allocator
# (1.1 GB measured on the A4000 under WSL: card used 9.73 GB with the allocator holding 8.6 GB, nothing else running)
STATUS = os.environ.get("TROBBIO_GPU_STATUS")
POLL_S = 5
DOWN_AFTER_S = 10  # other load seen this long -> drop to LOW
UP_AFTER_S = 60  # other load gone this long -> back to HIGH

_state = {"mode": None, "share": None, "others_gb": 0.0, "ours_gb": 0.0, "switches": 0, "oom_skipped_batches": 0,
          "peak_allocated_gb": 0.0, "cap_gb": 0.0}
_lock = threading.Lock()


def _log(msg: str) -> None:
    print(f"[gpu-governor {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _set_share(mode: str, share: float, total: int) -> None:
    lowering = _state["share"] is not None and share < _state["share"]
    frac = max(0.05, (share * total - CTX_GB * GB) / total)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    _state["cap_gb"] = round(frac * total / GB, 2)
    if lowering:
        torch.cuda.empty_cache()  # hand cached, unused blocks back to the card now
    with _lock:
        if _state["mode"] is not None:
            _state["switches"] += 1
        _state.update(mode=mode, share=share)


def _write_status() -> None:
    if not STATUS:
        return
    try:
        tmp = STATUS + ".tmp"
        with open(tmp, "w") as f:
            json.dump({**_state, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        os.replace(tmp, STATUS)
    except OSError:
        pass


def note_oom() -> None:
    """Called by the training loop when a batch did not fit and was skipped."""
    with _lock:
        _state["oom_skipped_batches"] += 1
        n = _state["oom_skipped_batches"]
    if n == 1 or n % 50 == 0:  # once in a while, not every batch
        _log(f"batch skipped: out of GPU memory at {_state['share']:.0%} share (skipped so far: {n})")


def _loop(total: int) -> None:
    over = under = 0.0
    while True:
        time.sleep(POLL_S)
        try:
            free, _ = torch.cuda.mem_get_info(0)
            ours = torch.cuda.memory_reserved(0) + CTX_GB * GB
            peak = torch.cuda.max_memory_allocated(0) / GB
        except Exception:
            continue
        others = max(0.0, (total - free - ours) / GB)
        with _lock:
            _state.update(others_gb=round(others, 2), ours_gb=round(ours / GB, 2), peak_allocated_gb=round(peak, 2))
        if others > OTHER_GB:
            over, under = over + POLL_S, 0.0
        else:
            over, under = 0.0, under + POLL_S
        if _state["mode"] == "high" and over >= DOWN_AFTER_S:
            _set_share("low", LOW, total)
            _log(f"other programs use {others:.1f} GB (> {OTHER_GB:g} GB): training limited to {LOW:.0%} of the card")
        elif _state["mode"] == "low" and under >= UP_AFTER_S:
            _set_share("high", HIGH, total)
            _log(f"other load gone for {UP_AFTER_S} s: training back to {HIGH:.0%} of the card")
        _write_status()


def start() -> None:
    if not torch.cuda.is_available():
        return
    total = torch.cuda.get_device_properties(0).total_memory
    _set_share("high", HIGH, total)
    _log(f"card {total / GB:.1f} GB: up to {HIGH:.0%} while alone, {LOW:.0%} while other programs use "
         f"> {OTHER_GB:g} GB, never below {LOW:.0%}")
    _write_status()
    threading.Thread(target=_loop, args=(total,), daemon=True, name="gpu-governor").start()
