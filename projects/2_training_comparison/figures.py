"""Figures for the training comparison, drawn from results/results.json (written by scripts/p2_analyze.py).

    python projects/2_training_comparison/figures.py

Static PNGs for the memo; every plotted value is also in results/tables.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RES = json.loads((HERE / "results" / "results.json").read_text())
OUT = HERE / "figures"
ARMS = RES["arms"]
LABEL = {
    "sft_more": "sft_more\nmore human references",
    "bc_filtered": "bc_filtered\nimitate the reward's favorite",
    "dpo": "dpo\npreference pairs",
    "rloo": "rloo\non-policy, KL anchor",
    "rloo/ungated": "rloo, ungated reward",
    "rloo/neutral": "rloo, length-neutral reward",
    "bc_filtered/ungated": "bc_filtered, ungated reward",
    "bc_filtered/neutral": "bc_filtered, length-neutral reward",
    "bc_random": "bc_random\nimitate a random sample",
    "rerank4": "best-of-4 rerank\nno training, 4x inference",
}
SHORT = {k: v.split("\n")[0] for k, v in LABEL.items()}
MAIN = [a for a in ("sft_more", "bc_filtered", "dpo", "rloo") if a in ARMS]


def fig_arms() -> None:
    """Raw and length-adjusted held-out gain for every arm."""
    groups = [("Main comparison (gated reward)", MAIN),
              ("Reward design", [a for a in ("rloo/ungated", "rloo/neutral", "bc_filtered/ungated", "bc_filtered/neutral") if a in ARMS]),
              ("Controls", [a for a in ("bc_random", "rerank4") if a in ARMS])]
    groups = [(g, arms) for g, arms in groups if arms]
    n_rows = sum(len(a) for _, a in groups) + len(groups)
    fig, ax = plt.subplots(figsize=(9.4, 0.62 * n_rows + 1.5))
    y, ticks, names = 0.0, [], []
    xs = [v for a in ARMS.values() for k in ("heldout", "heldout_len_adj") for v in (a[k]["lo"], a[k]["hi"])]
    lo, hi = min(xs + [0.0]), max(xs + [0.0])
    pad = 0.06 * (hi - lo)
    for g, arms in groups:
        ax.text(0.0, y, " " + g + " ", transform=ax.get_yaxis_transform(), fontsize=9, fontweight="bold", color=fs.INK, va="center", ha="left",
                bbox={"facecolor": fs.SURFACE, "edgecolor": "none", "pad": 1.0}, zorder=5)
        y += 1
        for a in arms:
            s = ARMS[a]
            fs.interval(ax, y - 0.16, s["heldout"], fs.SERIES[0])
            fs.interval(ax, y + 0.16, s["heldout_len_adj"], fs.SERIES[1])
            failed = s["guardrails"]["failed"]
            note = (f"{s['heldout']['mean']:+.2f} / {s['heldout_len_adj']['mean']:+.2f}   words x{s['words_ratio']:.2f}   gate fails {s['spec_fail_rate']:.0%}"
                    + (f"   breaks {', '.join(failed)}" if failed else ""))
            ax.text(1.015, y, note, transform=ax.get_yaxis_transform(), fontsize=8.5, color=fs.INK2, va="center", ha="left")
            ticks.append(y)
            names.append(LABEL[a])
            y += 1
    ax.set_yticks(ticks, names)
    ax.set_ylim(y - 0.4, -0.7)
    ax.set_xlim(lo - pad, hi + pad)
    ax.grid(axis="y", visible=False)
    fs.zero_line(ax)
    ax.set_xlabel("gain over the starting policy in held-out reward (s0 units; 95% interval over seeds x test chats)")
    ax.text(1.015, -0.35, "raw / adjusted", transform=ax.get_yaxis_transform(), fontsize=8.5, color=fs.INK2, va="center", ha="left",
            fontweight="bold")
    ax.plot([], [], marker="o", ms=7, mfc=fs.SERIES[0], mec=fs.SURFACE, lw=2, color=fs.SERIES[0], label="held-out reward, as measured")
    ax.plot([], [], marker="o", ms=7, mfc=fs.SERIES[1], mec=fs.SURFACE, lw=2, color=fs.SERIES[1], label="after removing what longer output alone predicts")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6, columnspacing=2.0)
    fs.save(fig, OUT / "arms.png")


def fig_reward_design() -> None:
    """The same algorithm under three reward designs: length, format and gain."""
    rows = [(name, arm) for name, arm in (("gated\n(main)", "rloo"), ("ungated", "rloo/ungated"), ("length-\nneutral", "rloo/neutral")) if arm in ARMS]
    if len(rows) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), gridspec_kw={"wspace": 0.36})
    x = np.arange(len(rows))
    names = [n for n, _ in rows]
    ax = axes[0]
    ax.bar(x, [ARMS[a]["words_ratio"] for _, a in rows], width=0.42, color=fs.SERIES[0])
    for xi, (_, a) in zip(x, rows, strict=True):
        ax.text(xi, ARMS[a]["words_ratio"] + 0.02, f"x{ARMS[a]['words_ratio']:.2f}", ha="center", va="bottom", fontsize=8.5, color=fs.INK)
    fs.reference_line(ax, 1.25, "guardrail 1.25", axis="y")
    ax.axhline(1.0, color=fs.AXIS, lw=1.0)
    ax.set_ylim(0, 1.45)
    ax.set_title("Mean words (x pi0)")
    ax = axes[1]
    ax.bar(x, [100 * ARMS[a]["spec_fail_rate"] for _, a in rows], width=0.42, color=fs.SERIES[0])
    for xi, (_, a) in zip(x, rows, strict=True):
        ax.text(xi, 100 * ARMS[a]["spec_fail_rate"] + 0.5, f"{ARMS[a]['spec_fail_rate']:.0%}", ha="center", va="bottom", fontsize=8.5, color=fs.INK)
    limit = 100 * (ARMS[rows[0][1]]["guardrails"]["G3_format"]["pi0"] + 0.03)
    fs.reference_line(ax, limit, f"guardrail {limit:.0f}%", axis="y")
    ax.set_ylim(0, limit + 4)
    ax.set_title("Format failures (%)")
    ax = axes[2]
    for xi, (_, a) in zip(x, rows, strict=True):
        for dx, key, color in ((-0.1, "heldout", fs.SERIES[0]), (0.1, "heldout_len_adj", fs.SERIES[1])):
            c = ARMS[a][key]
            ax.plot([xi + dx, xi + dx], [c["lo"], c["hi"]], color=color, lw=2, solid_capstyle="round")
            ax.plot([xi + dx], [c["mean"]], marker="o", ms=7, mfc=color, mec=fs.SURFACE, mew=1.5, lw=0)
    fs.zero_line(ax, "y")
    ax.plot([], [], marker="o", color=fs.SERIES[0], mec=fs.SURFACE, label="as measured")
    ax.plot([], [], marker="o", color=fs.SERIES[1], mec=fs.SURFACE, label="length-adjusted")
    top = max(ARMS[a]["heldout"]["hi"] for _, a in rows)
    ax.set_ylim(min(0.0, min(ARMS[a]["heldout_len_adj"]["lo"] for _, a in rows)) - 0.03, top + 0.2)
    ax.legend(loc="upper right", handlelength=1.2, borderaxespad=0.2)
    ax.set_title("Held-out gain (s0)")
    for ax in axes:
        ax.set_xticks(x, names)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.grid(axis="x", visible=False)
    fs.save(fig, OUT / "reward_design.png")


def fig_curves() -> None:
    """Learning curves on 64 validation chats: both reward models, and length."""
    arms = [a for a in MAIN if a in RES["curves"] and RES["curves"][a]["step"]]
    if not arms:
        return
    fig, axes = plt.subplots(2, len(arms), figsize=(2.45 * len(arms) + 0.6, 4.4), sharex=True, sharey="row",
                             gridspec_kw={"hspace": 0.16, "wspace": 0.08, "height_ratios": [1.25, 1]})
    axes = np.atleast_2d(axes).reshape(2, len(arms))
    for j, a in enumerate(arms):
        c = RES["curves"][a]
        steps = np.array(c["step"])
        top, bottom = axes[0, j], axes[1, j]
        ends = {}
        for key, color, name in (("probe_r_proxy", fs.SERIES[0], "proxy reward (trained on)"),
                                 ("probe_r_heldout", fs.SERIES[1], "held-out reward")):
            v = np.array(c[key]) - c[key][0]
            top.plot(steps, v, color=color, label=name if j == 0 else None)
            top.plot(steps[-1:], v[-1:], marker="o", ms=6, mfc=color, mec=fs.SURFACE, mew=1.2, lw=0)
            ends[key] = float(v[-1])
        upper = max(ends, key=ends.get)
        for key, value in ends.items():  # the two end values are often close: put one label above its point and one below
            top.annotate(f"{value:+.2f}", (steps[-1], value), xytext=(5, 6 if key == upper else -6), textcoords="offset points", fontsize=8.5,
                         color=fs.INK, va="center")
        fs.zero_line(top, "y")
        top.set_title(SHORT[a])
        w = np.array(c["probe_len_words"])
        bottom.plot(steps, w, color=fs.MUTED)
        bottom.plot(steps[-1:], w[-1:], marker="o", ms=6, mfc=fs.MUTED, mec=fs.SURFACE, mew=1.2, lw=0)
        bottom.annotate(f"{w[-1]:.0f}", (steps[-1], w[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=fs.INK, va="center",
                        annotation_clip=False)
        bottom.set_xlabel("optimizer steps")
        bottom.set_xticks([0, 16, 32, 48, 64])
        for ax in (top, bottom):
            ax.set_xlim(0, 88)
    axes[0, 0].set_ylabel("change from step 0 (s0)")
    axes[1, 0].set_ylabel("mean words")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.955), ncol=2, handlelength=1.6)
    fs.save(fig, OUT / "curves.png")


def fig_transfer() -> None:
    """Does a gain on the reward that was trained on carry to the reward that was held out? One dot per run."""
    runs = [r for r in RES["per_run"] if r["arm"] in MAIN]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    x = np.array([r["proxy_gain"] for r in runs])
    y = np.array([r["heldout_gain"] for r in runs])
    top = max(x.max(), y.max(), 0.1) * 1.18
    low = min(x.min(), y.min(), 0.0) - 0.05
    ax.plot([low, top], [low, top], color=fs.AXIS, lw=1.0)
    ax.text(top, top, "equal gain ", ha="right", va="top", fontsize=8.5, color=fs.INK2)
    t = RES["selection"]["transfer_best_of_4"]
    ax.plot([0, top], [0, t * top], color=fs.INK2, lw=1.2, ls=(0, (6, 4)))
    ax.annotate(f"selection alone ({t:.2f}) ", (top, t * top), xytext=(0, -6), textcoords="offset points", ha="right", va="top", fontsize=8.5, color=fs.INK2)
    control = np.array([r["arm"] == "sft_more" for r in runs])
    ax.scatter(x[~control], y[~control], s=64, color=fs.SERIES[0], edgecolor=fs.SURFACE, linewidth=1.5, zorder=3, label="trained on feedback")
    ax.scatter(x[control], y[control], s=52, facecolor=fs.SURFACE, edgecolor=fs.MUTED, linewidth=1.8, zorder=4, label="no feedback (sft_more)")
    place = {"rloo": ("right", "bottom", (10, -4), "left"),
             "bc_filtered": ("mean", "top", (0, 8), "center"), "dpo": ("mean", "top", (0, 8), "center")}
    for a in MAIN:
        if a == "sft_more":  # named in the legend
            continue
        pts = [(r["proxy_gain"], r["heldout_gain"]) for r in runs if r["arm"] == a]
        px, py = [q[0] for q in pts], [q[1] for q in pts]
        horiz, vert, offset, ha = place.get(a, ("mean", "top", (0, 8), "center"))
        cx = {"left": min(px), "right": max(px), "mean": float(np.mean(px))}[horiz]
        cy = max(py) if vert == "top" else min(py)
        ax.annotate(a, (cx, cy), xytext=offset, textcoords="offset points", ha=ha, va="center", fontsize=9, color=fs.INK)
    ax.legend(loc="lower right", handletextpad=0.3)
    fs.zero_line(ax, "x")
    fs.zero_line(ax, "y")
    ax.set_xlim(low, top)
    ax.set_ylim(low, top)
    ax.set_xlabel("gain in the proxy reward (trained on), s0")
    ax.set_ylabel("gain in the held-out reward, s0")
    fs.save(fig, OUT / "transfer.png")


def fig_reward_vs_judge() -> None:
    """The same four arms on two instruments: the held-out reward model and the blind judge that passed validation."""
    path = HERE.parent.parent / "runs" / "judge_packs" / "p2_arms" / "results.json"
    if not path.exists():
        return
    judged = json.loads(path.read_text())
    arms = [a for a in MAIN if a in judged["vs_baseline"]]
    if not arms:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 0.55 * len(arms) + 1.5), sharey=True, gridspec_kw={"wspace": 0.07})
    y = np.arange(len(arms))
    left, right = axes
    for yi, a in zip(y, arms, strict=True):
        c = ARMS[a]["heldout"]
        fs.interval(left, yi, c, fs.SERIES[0])
        left.annotate(f"{c['mean']:+.2f}", (c["hi"], yi), xytext=(6, 0), textcoords="offset points", va="center", ha="left", fontsize=8.5, color=fs.INK,
                      bbox={"facecolor": fs.SURFACE, "edgecolor": "none", "pad": 1.5}, zorder=5)
        j = judged["vs_baseline"][a]["content"]
        fs.interval(right, yi, {"mean": j["diff"], "lo": j["lo"], "hi": j["hi"]}, fs.SERIES[2])
        right.annotate(f"{j['diff']:+.2f}", (j["hi"], yi), xytext=(6, 0), textcoords="offset points", va="center", ha="left", fontsize=8.5, color=fs.INK)
    if "rerank4" in ARMS:  # measured on the same test chats and the same baseline as the arms
        best4 = ARMS["rerank4"]["heldout"]["mean"]
    else:  # before the reranking runs existed: the estimate from the feedback prompts
        best4 = next(c for c in RES["selection"]["curve"] if c["n"] == 4)["heldout_gain"]
    fs.reference_line(left, best4, "proxy's pick of 4 \nsamples, no training ", where=0.985, ha="right")
    human = judged["vs_baseline"]["reference"]["content"]["diff"]
    fs.reference_line(right, human, "human-written \nreference ", where=0.985, ha="right")
    for ax in axes:
        fs.zero_line(ax)
        ax.grid(axis="y", visible=False)
    left.set_yticks(y, [LABEL[a] for a in arms])
    left.set_ylim(len(arms) - 0.5, -0.9)
    left.set_xlim(min(0.0, min(ARMS[a]["heldout"]["lo"] for a in arms)) - 0.1, max(ARMS[a]["heldout"]["hi"] for a in arms) + 0.32)
    right.set_xlim(min(judged["vs_baseline"][a]["content"]["lo"] for a in arms) - 0.15, human + 0.18)
    left.set_title("Held-out reward model: gain over pi0")
    right.set_title("Blind judge: change in rating from pi0")
    left.set_xlabel("s0 units (3 seeds x 300 test chats)")
    right.set_xlabel(f"points on the 1 to 5 scale (seed 0, {judged['n_chats_scored']} test chats)")
    fs.save(fig, OUT / "reward_vs_judge.png")


if __name__ == "__main__":
    fs.apply()
    for f in (fig_arms, fig_reward_design, fig_curves, fig_transfer, fig_reward_vs_judge):
        f()
    print("written", sorted(p.name for p in OUT.glob("*.png")))
