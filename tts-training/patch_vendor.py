"""Two small fixes to finetune-hf-vits (run_vits_finetuning.py, commit 6f3f51f), applied by setup_env.sh:

1. Datasets: `dataset_name` may be a local folder written by prepare_data.py (Dataset.save_to_disk); the original
   script only accepts Hugging Face Hub datasets.
2. Final export: the model is built with torch.nn.utils.parametrizations.weight_norm (new API), but the end of
   training removes it with torch.nn.utils.remove_weight_norm (old API), which raises on current PyTorch, so the
   final model was never saved. Weight norm is now removed with the API that matches each layer.
Safe to run twice.
"""
import sys
from pathlib import Path

script = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "vendor/finetune-hf-vits/run_vits_finetuning.py"
s = script.read_text()


def later_fixes(s: str) -> str:
    """Fixes added after the first version; each one is applied only if it is missing."""
    # 4. Multi-speaker: the script sets the dataset format to the audio column only, which hides the existing
    #    speaker_id column from the data loader -> KeyError: 'speaker_id' at the first training step.
    old_fmt = 'vectorized_datasets.set_format(type="numpy", columns=[audio_column_name])'
    if old_fmt in s:
        s = s.replace(old_fmt, 'vectorized_datasets.set_format(type="numpy", columns=[audio_column_name]'
                      ' + ([speaker_id_column_name] if speaker_id_column_name else []))', 1)
        print("fix 4: speaker_id kept in the dataset format")
    # 5. GPU sharing: gpu_governor.py (next to this file) caps PyTorch's allocator at 90 % of the card, or 60 % while
    #    other programs use more than 2 GB, switching live. Replaces the first, fixed cap (TROBBIO_GPU_MEM_GB).
    gov = """    if os.environ.get("TROBBIO_TRAINING"):
        sys.path.insert(0, os.environ["TROBBIO_TRAINING"])
        import gpu_governor

        gpu_governor.start()
"""
    old_cap = """    _gb = float(os.environ.get("TROBBIO_GPU_MEM_GB") or 0)
    if _gb and torch.cuda.is_available():
        _total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, _gb * 1024**3 / _total), 0)
        print(f"GPU memory cap: {_gb} GB of {_total / 1024**3:.1f} GB")
"""
    if "gpu_governor.start()" not in s:
        anchor = "def main():\n"
        assert s.count(anchor) == 1, "main() not found"
        s = s.replace(old_cap, "", 1)
        s = s.replace(anchor, anchor + gov, 1)
        print("fix 5: GPU sharing (gpu_governor)")
    # 6. A batch that does not fit in the GPU share (possible at 60 %) is skipped instead of crashing the run.
    loop_start = "            with accelerator.accumulate(model, discriminator):\n"
    loop_end = "            # Checks if the accelerator has performed an optimization step behind the scenes\n"
    if "except torch.OutOfMemoryError:" not in s:
        assert s.count(loop_start) == 1 and s.count(loop_end) == 1, "training loop changed"
        a = s.index(loop_start)
        b = s.index(loop_end, a)
        body = s[a:b].rstrip("\n").split("\n")
        import re
        found = set()
        for line in body:  # every name the step assigns (also "a, b = ..."), so the tensors can be freed
            m = re.match(r"^ {16,}([a-z_][a-z0-9_, ]*?) = ", line)
            if m:
                found |= {n.strip() for n in m.group(1).split(",")}
        names = sorted(found - {"train_losses", "_", ""})
        wrapped = "            try:\n" + "\n".join(("    " + l) if l.strip() else l for l in body) + "\n"
        wrapped += "            except torch.OutOfMemoryError:\n"
        wrapped += "                " + " = ".join(names + ["None"]) + "\n"
        wrapped += """                gen_optimizer.zero_grad(set_to_none=True)
                disc_optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if "gpu_governor" in sys.modules:
                    sys.modules["gpu_governor"].note_oom()
                continue

"""
        s = s[:a] + wrapped + s[b:]
        print("fix 6: out-of-memory batches skipped")
    # 7. Final export: remove only the weight norms the script itself added (decoder, flow conv_pre/conv_post,
    #    discriminator). The WaveNet layers carry weight norm as part of the architecture; stripping it there made
    #    VitsModel.from_pretrained re-initialise them at random, i.e. a broken final model.
    old7 = "        _strip_weight_norm(model)\n"
    if old7 in s:
        s = s.replace(old7, """        for _m in [model.decoder, *model.discriminator.discriminators] + [
            _f for flow in model.flow.flows for _f in (flow.conv_pre, flow.conv_post)
        ]:
            _strip_weight_norm(_m)
""", 1)
        print("fix 7: final export keeps the WaveNet weight norm")
    # 9. Single speaker: the collator stores speaker_id=None, which is dropped from the batch on its way to the
    #    loop, so batch["speaker_id"] raised KeyError. A missing speaker id now means "no speaker".
    if 'speaker_id=batch["speaker_id"],' in s:
        s = s.replace('speaker_id=batch["speaker_id"],', 'speaker_id=batch.get("speaker_id"),')
        print("fix 9: single-speaker batches without speaker_id")
    return s



def fix_plot(script: Path) -> None:
    """8. utils/plot.py used FigureCanvasAgg.tostring_rgb(), removed in Matplotlib 3.10: the evaluation step
    (every eval_steps) crashed the run right after each checkpoint."""
    plot = script.parent / "utils" / "plot.py"
    t = plot.read_text()
    old = "np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)"
    if old in t:
        t = t.replace(old, "np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()")
        t = t.replace("    data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))\n", "")
        plot.write_text(t)
        print("fix 8: plots work with current Matplotlib")


fix_plot(script)

if "TROBBIO_PATCHED" in s:
    if "writer_batch_size=50" not in s:
        s = s.replace('desc="preprocess train dataset",', 'writer_batch_size=50,\n            desc="preprocess train dataset",', 1)
        print("added writer_batch_size")
    new = later_fixes(s)
    if new != s or "writer_batch_size=50" not in script.read_text():
        script.write_text(new)
    else:
        print("already patched")
    sys.exit(0)

HELPERS = '''
# TROBBIO_PATCHED: local datasets + weight-norm removal that works with torch.nn.utils.parametrizations
def _load_split(name, config_name=None, split=None, cache_dir=None, token=None):
    if os.path.isdir(name):
        from datasets import load_from_disk

        return load_from_disk(name)[split]
    return load_dataset(name, config_name, split=split, cache_dir=cache_dir, token=token)


def _strip_weight_norm(module):
    from torch.nn.utils import parametrize

    for m in list(module.modules()):
        if parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
        elif hasattr(m, "weight_g") and hasattr(m, "weight_v"):
            torch.nn.utils.remove_weight_norm(m)

'''
anchor = "\nlogger = logging.getLogger(__name__)"
assert s.count(anchor) == 1, "anchor not found"
s = s.replace(anchor, HELPERS + anchor, 1)

old_load = "load_dataset(\n            data_args.dataset_name,"
assert s.count(old_load) == 2, "dataset loading code changed"
s = s.replace(old_load, "_load_split(\n            data_args.dataset_name,")

old_norm = """        # add weight norms
        for disc in model.discriminator.discriminators:
            disc.remove_weight_norm()
        model.decoder.remove_weight_norm()
        for flow in model.flow.flows:
            torch.nn.utils.remove_weight_norm(flow.conv_pre)
            torch.nn.utils.remove_weight_norm(flow.conv_post)
"""
assert s.count(old_norm) == 1, "final export code changed"
s = s.replace(old_norm, "        # remove weight norms (works for both weight-norm APIs)\n        _strip_weight_norm(model)\n")
# 3. Memory: the pre-processing map keeps 1000 examples' spectrograms per worker in RAM before writing them
#    (datasets' default writer_batch_size); on 25 h of 20 s clips that filled the 31 GB and WSL restarted.
old_map = """            remove_columns=remove_columns,
            num_proc=num_workers,
            desc="preprocess train dataset",
        )"""
assert s.count(old_map) == 1, "pre-processing map changed"
s = s.replace(old_map, """            remove_columns=remove_columns,
            num_proc=num_workers,
            writer_batch_size=50,
            desc="preprocess train dataset",
        )""")
s = later_fixes(s)
script.write_text(s)
print("patched", script)
