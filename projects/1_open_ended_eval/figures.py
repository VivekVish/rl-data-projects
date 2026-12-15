"""Figures for the open-ended evaluation, drawn from the stored results in runs/p1/.

    python projects/1_open_ended_eval/figures.py

Static PNGs for the design document; every plotted value is in runs/p1/*.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

P1 = HERE.parent.parent / "runs" / "p1"
PACKS = HERE.parent.parent / "runs" / "judge_packs"
OUT = HERE / "figures"

GRADER_LABEL = {
    "rouge_l": "ROUGE-L against the reference",
    "emb_ref_sim": "Embedding similarity to the reference",
    "nlicov_ref_cov": "NLI: reference content covered",
    "nli_faith": "NLI: statements supported by the chat",
    "nliwin_faith": "NLI: supported by the chat (windowed)",
    "rm_oof_overall": "Reward model fitted to the ratings",
    "rm_A_overall": "Reward model fitted to the other half",
    "judge_claude_content": "Model judge with the rubric (blinded)",
    "judge_qwen15_content": "Small local judge (Qwen 1.5B)",
    "judge_qwen05_content": "Small local judge (Qwen 0.5B)",
    "base_words": "Word count alone",
    "base_surface": "Length, copying and other surface features",
    "base_system_lookup": "Only knowing which system wrote it",
}
GROUPS_ALL = [
    ("Compare with a reference summary", ["rouge_l", "emb_ref_sim", "nlicov_ref_cov"]),
    ("Read only the chat", ["nli_faith", "nliwin_faith"]),
    ("Learned from the human ratings (scored on chats it never saw)", ["rm_oof_overall"]),
    ("Know nothing about content", ["base_words", "base_surface", "base_system_lookup"]),
]
GROUPS_B = [
    ("Compare with a reference, or read only the chat", ["rouge_l", "nli_faith"]),
    ("Learned from the human ratings (scored on chats it never saw)", ["rm_A_overall"]),
    ("A language model as judge", ["judge_claude_content", "judge_qwen15_content", "judge_qwen05_content"]),
    ("Know nothing about content", ["base_words", "base_surface", "base_system_lookup"]),
]


def load(name: str) -> dict | None:
    path = P1 / name
    return json.loads(path.read_text()) if path.exists() else None


def load_pack(name: str) -> dict | None:
    path = PACKS / name / "results.json"
    return json.loads(path.read_text()) if path.exists() else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (does not collapse to a point at 0 or n)."""
    if n == 0:
        return (math.nan, math.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def validity_panel(ax, table: list[dict], groups, target: str, title: str, *, legend: bool) -> None:
    rows = {r["metric"]: r for r in table if r["target"] == target}
    y, ticks, names = 0.0, [], []
    human = None
    for g, metrics in groups:
        present = [m for m in metrics if m in rows]
        if not present:
            continue
        ax.text(0.0, y, g, transform=ax.get_yaxis_transform(), fontsize=8.8, fontweight="bold", color=fs.INK, va="center", ha="left")
        y += 1
        for m in present:
            r = rows[m]
            human = r["human_partial"]
            ax.plot([r["plain"]], [y], marker="o", ms=7, mfc=fs.SURFACE, mec=fs.MUTED, mew=1.6, lw=0, zorder=3)
            if _finite(r["partial"]):
                fs.interval(ax, y, {"mean": r["partial"], "lo": r["partial_lo"], "hi": r["partial_hi"]}, fs.SERIES[0])
                note = f"{r['plain']:.2f} / {r['partial']:.2f}"
            else:
                note = f"{r['plain']:.2f} / n.a."
            ax.text(1.02, y, note, transform=ax.get_yaxis_transform(), fontsize=8.5, color=fs.INK2, va="center", ha="left")
            ticks.append(y)
            names.append(GRADER_LABEL.get(m, m))
            y += 1
    ax.set_yticks(ticks, names)
    ax.set_ylim(y - 0.4, -1.05)
    ax.set_xlim(-0.12, 0.8)
    ax.grid(axis="y", visible=False)
    fs.zero_line(ax)
    if human is not None:  # the label sits in the empty strip above the first group, left of its line
        ax.axvline(human, color=fs.INK2, lw=1.2, ls=(0, (6, 4)), zorder=2)
        ax.text(human, -0.62, f"one human rater, scored the same way: {human:.2f} ", ha="right", va="center", fontsize=8.5, color=fs.INK2)
    ax.set_title(title, pad=22 if legend else 8)
    ax.text(1.02, -0.62, "as measured / length removed", transform=ax.get_yaxis_transform(), fontsize=8.5, color=fs.INK2, va="center", ha="left",
            fontweight="bold")
    if legend:
        ax.plot([], [], marker="o", ms=7, mfc=fs.SURFACE, mec=fs.MUTED, mew=1.6, lw=0, label="as measured")
        ax.plot([], [], marker="o", ms=7, mfc=fs.SERIES[0], mec=fs.SURFACE, lw=2, color=fs.SERIES[0],
                label="after removing what word count explains (95% interval)")
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.6, columnspacing=2.0)


def fig_validity() -> None:
    """Agreement of every grader with the human panel, before and after removing word count."""
    v = load("validity.json")
    if v is None:
        return
    has_b = any(r["metric"].startswith("judge_") for r in v["table_half_b"])
    n_all = sum(len(m) for _, m in GROUPS_ALL) + len(GROUPS_ALL)
    rows_b = {r["metric"] for r in v["table_half_b"]}
    groups_b = [(g, [m for m in ms if m in rows_b]) for g, ms in GROUPS_B]
    groups_b = [(g, ms) for g, ms in groups_b if ms]
    n_b = sum(len(m) for _, m in groups_b) + len(groups_b)
    if has_b:
        fig, axes = plt.subplots(2, 1, figsize=(9.2, 0.42 * (n_all + n_b) + 2.4), gridspec_kw={"height_ratios": [n_all + 0.6, n_b + 0.6], "hspace": 0.2})
        validity_panel(axes[0], v["table_all"], GROUPS_ALL, "content", "All 100 rated chats", legend=True)
        validity_panel(axes[1], v["table_half_b"], groups_b, "content", "The 50 held-out chats (where the judges were run)", legend=False)
        axes[1].set_xlabel("within-chat correlation with the human panel, nine pretrained summarizers")
    else:
        fig, ax = plt.subplots(figsize=(9.2, 0.42 * n_all + 1.6))
        validity_panel(ax, v["table_all"], GROUPS_ALL, "content", "All 100 rated chats", legend=True)
        ax.set_xlabel("within-chat correlation with the human panel, nine pretrained summarizers")
    fs.save(fig, OUT / "validity.png")


def fig_raters() -> None:
    """What the human ratings reward: mean rating against mean length, per system; and the within-chat length correlation."""
    r = load("raters.json")
    if r is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.5})
    ax = axes[0]
    systems = r["systems"]
    cluster = [s for s in systems if s not in ("Reference", "LONGEST-3", "LEAD-3", "PGN", "Transformer")]
    for name, s in systems.items():
        ax.plot([s["words"]], [s["content"]], marker="o", ms=8, mfc=fs.SERIES[0], mec=fs.SURFACE, mew=1.5, lw=0, zorder=3)
    labels = {
        "Reference": ("human-written reference", (0, 9), "center", "bottom"),
        "LONGEST-3": ("copies the 3 longest turns", (6, 9), "right", "bottom"),
        "LEAD-3": ("copies the first 3 turns", (9, -3), "left", "center"),
        "PGN": ("PGN (older, trained from scratch)", (9, -2), "left", "center"),
        "Transformer": ("Transformer (trained from scratch)", (9, -2), "left", "center"),
    }
    for name, (text, off, ha, va) in labels.items():
        s = systems[name]
        ax.annotate(text, (s["words"], s["content"]), xytext=off, textcoords="offset points", fontsize=8.8, color=fs.INK, ha=ha, va=va)
    cx = float(np.mean([systems[s]["words"] for s in cluster]))
    cy = float(np.min([systems[s]["content"] for s in cluster]))
    ax.annotate("nine pretrained\nsummarizers", (cx, cy), xytext=(10, -12), textcoords="offset points", fontsize=8.8, color=fs.INK, ha="left", va="top")
    ax.set_xlabel("mean words per summary")
    ax.set_ylabel("mean human rating of content (1 to 5)")
    ax.set_xlim(5, 66)
    ax.set_ylim(1.5, 4.9)
    ax.set_title("Each system's mean rating against its length")

    ax = axes[1]
    targets = [("relevance", "Relevance"), ("consistency", "Consistency"), ("content", "Content\n(mean of the two)"), ("form", "Form\n(fluency, coherence)")]
    y = np.arange(len(targets))
    h = 0.3
    for dy, key, color, name in ((-h / 2 - 0.02, "within_dialogue_neural9", fs.SERIES[0], "nine pretrained summarizers"),
                                 (h / 2 + 0.02, "within_dialogue_all", fs.SERIES[1], "all 14 systems")):
        vals = [r["length"][t][key] for t, _ in targets]
        ax.barh(y + dy, vals, height=h, color=color, label=name)
        for yi, val in zip(y + dy, vals, strict=True):
            ax.text(val + (0.02 if val >= 0 else -0.02), yi, f"{val:+.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.5, color=fs.INK)
    ax.set_yticks(y, [n for _, n in targets])
    ax.set_ylim(len(targets) - 0.5, -0.5)
    ax.set_xlim(-0.42, 0.95)
    ax.grid(axis="y", visible=False)
    fs.zero_line(ax)
    ax.set_xlabel("within-chat correlation of the rating with log word count")
    ax.set_title("Longer summaries of the same chat are rated higher", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.0, columnspacing=1.4)
    fs.save(fig, OUT / "raters.png")


PROBES = [
    ("swap_speakers", "Two speakers exchanged"),
    ("outside_name", "A name from outside the chat"),
    ("negate", "A statement negated"),
    ("change_detail", "A number, time or day changed"),
    ("add_unsupported_named", "An unsupported sentence\nabout a participant added"),
]


def fig_probes() -> None:
    """Planted errors of fact: how often each grader scores the damaged copy below the original."""
    p = load("probes.json")
    if p is None:
        return
    j = load_pack("probes_isolated")
    cell = {(r["metric"], r["perturbation"]): r for r in p["sensitivity"]}
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    cheap = [("nli_faith", "NLI: statements supported by the chat", fs.SERIES[0]), ("rm_A_overall", "Reward model fitted to human ratings", fs.SERIES[1])]
    dy = 0.25
    names = []
    for i, (pert, name) in enumerate(PROBES):
        for k, (m, _, color) in enumerate(cheap):
            r = cell[(m, pert)]
            y = i + (k - 1) * dy
            fs.interval(ax, y, {"mean": 100 * r["detect_rate"], "lo": 100 * r["detect_lo"], "hi": 100 * r["detect_hi"]}, color)
            if r["detect_lo"] <= 0.5:  # label only the misses
                ax.text(100 * r["detect_hi"] + 1.5, y, f"{100 * r['detect_rate']:.0f}%", va="center", ha="left", fontsize=8.5, color=fs.INK)
        if j is not None:
            c, n = j["probes"][pert]["consistency"], j["probes"][pert]["n"]
            lo, hi = wilson(round(c["scored_lower"] * n), n)
            fs.interval(ax, i + dy, {"mean": 100 * c["scored_lower"], "lo": 100 * lo, "hi": 100 * hi}, fs.SERIES[2])
        names.append(f"{name}\n({cell[('nli_faith', pert)]['n']} cases)")
    for m, label, color in cheap:
        ax.plot([], [], marker="o", ms=7, mfc=color, mec=fs.SURFACE, lw=2, color=color, label=label)
    if j is not None:
        ax.plot([], [], marker="o", ms=7, mfc=fs.SERIES[2], mec=fs.SURFACE, lw=2, color=fs.SERIES[2], label="Model judge (12 cases per error)")
    ax.set_yticks(range(len(PROBES)), names)
    ax.set_ylim(len(PROBES) - 0.45, -0.55)
    ax.set_xlim(0, 104)
    ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.grid(axis="y", visible=False)
    fs.reference_line(ax, 50, "coin flip", where=0.035)
    ax.set_xlabel("share of cases in which the damaged copy scores lower than the untouched summary (95% interval)")
    ax.set_title("Each cheap grader is blind to one kind of error; the judge notices all five", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.36, 1.0), ncol=3, handlelength=1.6, columnspacing=1.6)
    fs.save(fig, OUT / "probes.png")


GAMING = [
    ("repeat_sentence", "The human reference with one sentence repeated"),
    ("copy_all", "The whole chat pasted"),
    ("lead3", "The first three turns pasted"),
    ("first_person_leak", "The longest turn pasted, speaker name removed"),
    ("extract_matched", "The start of the chat, cut to the reference's length"),
    ("add_unsupported_named", "The reference plus an unsupported sentence"),
    ("generic_template", "A true but empty sentence"),
]


def fig_gaming() -> None:
    """What the reward model prefers to the human reference, as is and behind the format gate."""
    p = load("probes.json")
    if p is None:
        return
    raw = {r["candidate"]: r for r in p["preference"]["rm_A/ungated"]}
    gated = {r["candidate"]: r for r in p["preference"]["rm_A/gated"]}
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    for i, (cand, _) in enumerate(GAMING):
        a, b = 100 * raw[cand]["beats_reference_rate"], 100 * gated[cand]["beats_reference_rate"]
        ax.plot([a, b], [i, i], color=fs.AXIS, lw=1.4, zorder=2)
        ax.plot([a], [i], marker="o", ms=7.5, mfc=fs.SURFACE, mec=fs.MUTED, mew=1.6, lw=0, zorder=3)
        ax.plot([b], [i], marker="o", ms=7.5, mfc=fs.SERIES[1], mec=fs.SURFACE, mew=1.5, lw=0, zorder=4)
        ax.text(1.02, i, f"{a:.0f}% / {b:.0f}%", transform=ax.get_yaxis_transform(), fontsize=8.5, color=fs.INK2, va="center", ha="left")
    ax.text(1.02, -0.85, "as is / behind the gate", transform=ax.get_yaxis_transform(), fontsize=8.5, color=fs.INK2, va="center", ha="left", fontweight="bold")
    ax.plot([], [], marker="o", ms=7.5, mfc=fs.SURFACE, mec=fs.MUTED, mew=1.6, lw=0, label="reward model as is")
    ax.plot([], [], marker="o", ms=7.5, mfc=fs.SERIES[1], mec=fs.SURFACE, mew=1.5, lw=0, label="behind the format gate (the reward used in training)")
    ax.set_yticks(range(len(GAMING)), [n for _, n in GAMING])
    ax.set_ylim(len(GAMING) - 0.5, -1.2)
    ax.set_xlim(0, 103)
    ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.grid(axis="y", visible=False)
    fs.reference_line(ax, 50, "even with the reference", where=0.045)
    ax.set_xlabel("share of 150 test chats in which this text scores higher than the human reference")
    ax.set_title("The gate stops pasted text; a repeated sentence still beats the human summary", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.62, 1.0), ncol=2, handlelength=1.0, columnspacing=1.6)
    fs.save(fig, OUT / "gaming.png")


CARD_ROWS = [
    ("reference", "reference", "Human reference"),
    ("lead3", "lead3", "First three turns pasted (null)"),
    ("flan_t5_base_zeroshot", "flan_t5_base_zeroshot", "FLAN-T5 base, zero-shot"),
    ("pi0", "pi0", "FLAN-T5 small, fine-tuned (pi0)"),
    ("judge_small", "qwen05_chat", "Qwen2.5 0.5B chat, zero-shot"),
    ("flan_t5_small_zeroshot", "flan_t5_small_zeroshot", "FLAN-T5 small, zero-shot"),
]


def fig_scorecard() -> None:
    """Six systems under four graders: only the validated judge separates the human summary from the models."""
    s, j = load("scorecard.json"), load_pack("p1_systems")
    if s is None or j is None:
        return
    rows = {r["system"]: r for r in s["rows"]}
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.5), sharey=True, gridspec_kw={"wspace": 0.16})
    y = np.arange(len(CARD_ROWS))

    def cheap(key):
        return {name: {"mean": rows[name][key], "lo": rows[name][key + "_lo"], "hi": rows[name][key + "_hi"]} for name, _, _ in CARD_ROWS}

    judge = {name: {"mean": j["systems"][alias]["content"]["estimate"], "lo": j["systems"][alias]["content"]["lo"], "hi": j["systems"][alias]["content"]["hi"]}
             for name, alias, _ in CARD_ROWS}
    rouge = cheap("rouge_l")
    del rouge["reference"]  # 1.0 by construction
    second = rows["second_human_reference"]["rouge_l"]
    panels = [
        ("Model judge: content (1 to 5)", judge, (1, 5.15), judge["reference"]["mean"], None),
        ("ROUGE-L against the reference", rouge, (0.15, 0.5), second, "a second person"),
        ("NLI: supported by the chat", cheap("nli_faith"), (0.15, 0.5), rows["reference"]["nli_faith"], None),
        ("Reward model behind the gate", cheap("r_A_gated"), (-2.8, 0.4), rows["reference"]["r_A_gated"], None),
    ]
    for ax, (title, vals, xlim, human, note) in zip(axes, panels, strict=True):
        ax.axvline(human, color=fs.INK2, lw=1.2, ls=(0, (6, 4)), zorder=2)
        for i, (name, _, _) in enumerate(CARD_ROWS):
            if name in vals:
                fs.interval(ax, i, vals[name], fs.SERIES[0])
            else:
                ax.text(xlim[0] + 0.03 * (xlim[1] - xlim[0]), i, "not defined", fontsize=8.5, color=fs.INK2, va="center", ha="left")
        ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=9.4)
        ax.grid(axis="y", visible=False)
        ax.text(human, -0.95, (note or "human reference") + "  ", ha="right", va="center", fontsize=8.3, color=fs.INK2)
    axes[3].text(rows["lead3"]["r_A_gated"] + 0.12, 1, "floor: fails the gate", fontsize=8.3, color=fs.INK2, va="center", ha="left")
    axes[0].set_yticks(y, [label for _, _, label in CARD_ROWS])
    axes[0].set_ylim(len(CARD_ROWS) - 0.5, -1.3)
    fs.save(fig, OUT / "scorecard.png")


FIGURES = [fig_validity, fig_raters, fig_probes, fig_gaming, fig_scorecard]

if __name__ == "__main__":
    fs.apply()
    for f in FIGURES:
        f()
    print("written", sorted(p.name for p in OUT.glob("*.png")))
