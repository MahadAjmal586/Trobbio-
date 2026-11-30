"""Aggregate tts_runs.jsonl + asr_scores.jsonl into summary CSVs and charts.

Usage:
    <asr-venv>/bin/python make_report.py
Writes results/summary_*.csv and results/*.png; REPORT.md is written by hand from these.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
RES = HERE / "results"
ORDER = ["kokoro", "chatterbox-turbo", "chatterbox"]
COLOR = {"kokoro": "#2a78d6", "chatterbox-turbo": "#eb6834", "chatterbox": "#1baf7a"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
CATS = ["finance", "tongue_twister", "edge_case", "long_paragraph"]

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
})


def load(name):
    return pd.DataFrame([json.loads(l) for l in (RES / name).open()])


def p95(s):
    return s.quantile(0.95)


def main():
    runs = load("tts_runs.jsonl")
    meta = runs[runs["mode"] == "_meta"][["model", "load_s", "cold_first_call_s"]].groupby("model").last()
    runs = runs[runs["mode"] != "_meta"]
    asr = load("asr_scores.jsonl")
    df = runs.merge(asr[["model", "mode", "id", "rep", "hyp", "hyp_norm", "ref_norm", "wer",
                         "digit_er", "digits_exact"]], on=["model", "mode", "id", "rep"], how="left")
    df.to_csv(RES / "all_runs.csv", index=False)

    # --- latency / resources (raw mode = what production would send) ---
    lat = df.groupby(["model", "mode"]).agg(
        n=("gen_s", "size"),
        gen_mean=("gen_s", "mean"), gen_p50=("gen_s", "median"), gen_p95=("gen_s", p95),
        gen_max=("gen_s", "max"),
        ttfa_p50=("ttfa_s", "median"), ttfa_p95=("ttfa_s", p95),
        rtf_mean=("rtf", "mean"), rtf_p95=("rtf", p95),
        audio_mean=("audio_s", "mean"),
        chars_per_s=("chars", lambda c: c.sum() / df.loc[c.index, "gen_s"].sum()),
        peak_vram_gb=("peak_vram_gb", "max"), peak_reserved_gb=("peak_reserved_gb", "max"),
        peak_rss_gb=("peak_rss_gb", "max"),
    ).reset_index().join(meta, on="model")
    lat.to_csv(RES / "summary_latency.csv", index=False)

    lat_cat = df[df["mode"] == "raw"].groupby(["model", "category"]).agg(
        gen_p50=("gen_s", "median"), gen_p95=("gen_s", p95), ttfa_p95=("ttfa_s", p95),
        rtf_mean=("rtf", "mean"), audio_mean=("audio_s", "mean")).reset_index()
    lat_cat.to_csv(RES / "summary_latency_by_category.csv", index=False)

    # --- accuracy ---
    acc = df.groupby(["model", "mode"]).agg(
        wer_mean=("wer", "mean"), wer_median=("wer", "median"),
        digit_er_mean=("digit_er", "mean"),
        digits_exact_pct=("digits_exact", lambda s: 100 * s.mean()),
        clips_wer_gt_30pct=("wer", lambda s: int((s > 0.3).sum())),
    ).reset_index()
    # consistency: items where all repeats got every digit right
    per_item = df.groupby(["model", "mode", "id"])["digits_exact"].agg(["all", "any"]).reset_index()
    per_item["flaky"] = per_item["any"] & ~per_item["all"]  # right on some repeats, wrong on others
    cons = per_item.groupby(["model", "mode"]).agg(
        items_all_reps_exact=("all", "sum"), items_flaky=("flaky", "sum")).reset_index()
    acc = acc.merge(cons, on=["model", "mode"])
    acc.to_csv(RES / "summary_accuracy.csv", index=False)

    acc_cat = df.groupby(["model", "mode", "category"]).agg(
        wer_mean=("wer", "mean"), digit_er_mean=("digit_er", "mean"),
        digits_exact_pct=("digits_exact", lambda s: 100 * s.mean())).reset_index()
    acc_cat.to_csv(RES / "summary_accuracy_by_category.csv", index=False)

    per_sent = df[df["mode"] == "raw"].groupby(["id", "model"]).agg(
        gen_mean=("gen_s", "mean"), audio_mean=("audio_s", "mean"), wer=("wer", "mean"),
        digits_exact=("digits_exact", "sum")).unstack("model")
    per_sent.to_csv(RES / "summary_per_sentence_raw.csv")

    # worst failures for the report
    worst = df[df["mode"] == "raw"].sort_values(["digit_er", "wer"], ascending=False)
    worst.groupby("model").head(8)[["model", "id", "rep", "digit_er", "wer", "ref_norm", "hyp_norm", "wav"]] \
        .to_csv(RES / "worst_raw.csv", index=False)

    charts(df)
    print(lat.round(3).to_string())
    print(acc.round(3).to_string())
    print(acc_cat.round(3).to_string())
    print(lat_cat.round(3).to_string())


def charts(df):
    raw = df[df["mode"] == "raw"]

    # 1. generation time distribution per model (strip + p50/p95 ticks)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, m in enumerate(ORDER):
        s = raw[raw["model"] == m]["gen_s"]
        jitter = (pd.Series(range(len(s))) % 15 - 7) * 0.018
        ax.scatter(i + jitter.values, s.values, s=10, color=COLOR[m], alpha=0.55, linewidths=0)
        for q, lw in ((0.5, 2), (0.95, 2)):
            v = s.quantile(q)
            ax.hlines(v, i - 0.3, i + 0.3, color=INK, linewidth=lw if q == 0.5 else 1,
                      linestyles="-" if q == 0.5 else "--")
            ax.text(i + 0.33, v, f"{'p50' if q == 0.5 else 'p95'} {v:.2f}s", va="center",
                    fontsize=8.5, color=INK2)
    ax.set_xticks(range(3), ORDER)
    ax.set_xlim(-0.6, 2.9)
    ax.set_ylabel("Total synthesis time per item (s)")
    ax.set_title("Synthesis time per corpus item, raw finance text (42 items x 3 runs)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(RES / "chart_latency.png", dpi=150)
    plt.close(fig)

    # 2. RTF vs input length
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for m in ORDER:
        s = raw[raw["model"] == m]
        ax.scatter(s["chars"], s["gen_s"], s=16, color=COLOR[m], alpha=0.7, label=m,
                   edgecolors=SURF, linewidths=0.6)
    ax.set_xlabel("Input length (characters)")
    ax.set_ylabel("Total synthesis time (s)")
    ax.set_title("Synthesis time grows with input length", loc="left", fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "chart_time_vs_length.png", dpi=150)
    plt.close(fig)

    # 3. digit exact-match by category, raw vs spoken (small multiples, one per mode)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, mode in zip(axes, ["raw", "spoken"]):
        sub = df[df["mode"] == mode]
        w = 0.26
        for j, m in enumerate(ORDER):
            vals = [100 * sub[(sub["model"] == m) & (sub["category"] == c)]["digits_exact"].mean() for c in CATS]
            xs = [k + (j - 1) * (w + 0.02) for k in range(len(CATS))]
            ax.bar(xs, vals, width=w, color=COLOR[m], label=m)
            for x, v in zip(xs, vals):
                ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(range(len(CATS)), [c.replace("_", "\n") for c in CATS])
        ax.set_ylim(0, 110)
        ax.set_title(f"{mode} input", loc="left", fontsize=10.5)
    axes[0].set_ylabel("Clips with every digit correct (%)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle("Digit accuracy by category (Whisper round-trip)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(RES / "chart_digit_accuracy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
