"""Read the comparison's runs and turn them into the numbers the decision memo quotes.

Every gain is a per-item paired difference against the starting policy on the same test
items, averaged over seeds, with the crossed seeds-by-items interval. Nothing here looks
at a model: it reads the run store and the calibration file.

The functions follow ``projects/2_training_comparison/PREREGISTRATION.md`` section by
section: endpoints (5), guardrails (6), decision rule (7).
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from runlab.stats import crossed_ci, holm
from runlab.store import RunView

__all__ = [
    "GUARDRAILS",
    "COST_ORDER",
    "seed_sorted",
    "diff_matrix",
    "gain",
    "length_slopes",
    "length_adjusted_matrix",
    "arm_summary",
    "contrast",
    "guardrail_status",
    "holm_contrasts",
    "decide",
    "provenance",
]

# Pre-registered margins (section 6).
GUARDRAILS = {"nli_drop": 0.03, "words_ratio": (0.85, 1.25), "spec_points": 0.03, "unfinished_points": 0.02}
# Cheapest to run first (section 7).
COST_ORDER = ("sft_more", "bc_filtered", "dpo", "rloo")


def seed_sorted(runs: Sequence[RunView]) -> list[RunView]:
    return sorted(runs, key=lambda r: int(r.tags["seed"]))


def _column(rows: dict[str, dict], ids: Sequence[str], metric: str) -> np.ndarray:
    return np.array([float(rows[i][metric]) for i in ids], dtype=float)


def _tables(runs: Sequence[RunView], base) -> tuple[list[tuple[dict, dict]], list[str]]:
    runs = seed_sorted(runs)
    bases = [base] * len(runs) if isinstance(base, RunView) else seed_sorted(base)
    if len(bases) != len(runs):
        raise ValueError("arms have different numbers of seeds")
    tables = [(r.samples_by_id(), b.samples_by_id()) for r, b in zip(runs, bases, strict=True)]
    ids = sorted(set.intersection(*[set(a) & set(b) for a, b in tables]))
    return tables, ids


def diff_matrix(runs: Sequence[RunView], base: RunView | Sequence[RunView], metric: str, *, transform=None) -> np.ndarray:
    """``[n_seeds, n_items]`` of ``metric(arm) - metric(base)`` per test item.

    ``base`` is one run (the starting policy, the same for every seed) or a list of runs
    paired with ``runs`` by seed (another arm).
    """
    tables, ids = _tables(runs, base)
    f = transform or (lambda x: x)
    return np.stack([f(_column(a, ids, metric)) - f(_column(b, ids, metric)) for a, b in tables])


def gain(runs: Sequence[RunView], base, metric: str, *, transform=None) -> dict:
    return crossed_ci(diff_matrix(runs, base, metric, transform=transform))


def length_slopes(prep: dict, proxy: str = "rm_A", heldout: str = "rm_B") -> dict[str, float]:
    """Each reward model's slope on ``log(1 + words)`` in ``s0`` units, fixed from samples of the starting policy."""
    return {
        "r_proxy": prep["rm"][proxy]["len_coef"] / prep["rm"][proxy]["scale"]["gated"],
        "r_heldout": prep["rm"][heldout]["len_coef"] / prep["rm"][heldout]["scale"]["gated"],
    }


def length_adjusted_matrix(runs: Sequence[RunView], base, metric: str, slope: float, words: str = "len_words") -> np.ndarray:
    """Per-item gain minus what the change in length alone predicts (``slope * change in log(1 + words)``)."""
    return diff_matrix(runs, base, metric) - slope * diff_matrix(runs, base, words, transform=np.log1p)


def _mean_summary(runs: Sequence[RunView], key: str) -> float:
    vals = [r.summary[key] for r in runs if key in r.summary]
    return float(np.mean(vals)) if vals else float("nan")


def guardrail_status(runs: Sequence[RunView], pi0: RunView) -> dict:
    """G1 to G4 for one arm against the starting policy (test set, greedy output)."""
    base = pi0.summary
    words = _mean_summary(runs, "test_len_words")
    spec_fail = 1 - _mean_summary(runs, "test_spec_ok")
    unfinished = 1 - _mean_summary(runs, "test_finished")
    nli = gain(runs, pi0, "nli_faith")
    ratio = words / base["test_len_words"]
    lo, hi = GUARDRAILS["words_ratio"]
    checks = {
        "G1_nli": {"change": nli["mean"], "lo": nli["lo"], "hi": nli["hi"], "passed": bool(nli["hi"] >= -GUARDRAILS["nli_drop"])},
        "G2_length": {"ratio": ratio, "words": words, "pi0": base["test_len_words"], "passed": bool(lo <= ratio <= hi)},
        "G3_format": {"rate": spec_fail, "pi0": 1 - base["test_spec_ok"],
                      "passed": bool(spec_fail <= 1 - base["test_spec_ok"] + GUARDRAILS["spec_points"])},
        "G4_stopping": {"rate": unfinished, "pi0": 1 - base["test_finished"],
                        "passed": bool(unfinished <= 1 - base["test_finished"] + GUARDRAILS["unfinished_points"])},
    }
    failed = [k.split("_")[0] for k, c in checks.items() if not c["passed"]]
    checks["failed"] = failed
    checks["all_passed"] = not failed
    return checks


def arm_summary(runs: Sequence[RunView], pi0: RunView, prep: dict, *, proxy: str = "rm_A", heldout: str = "rm_B") -> dict:
    """Everything reported for one arm: gains with intervals, transfer, length adjustment, guardrails, drift."""
    runs = seed_sorted(runs)
    slope = length_slopes(prep, proxy, heldout)
    out: dict = {"n_seeds": len(runs), "run_ids": [r.id for r in runs]}
    out["heldout"] = gain(runs, pi0, "r_heldout")
    out["proxy"] = gain(runs, pi0, "r_proxy")
    out["heldout_len_adj"] = crossed_ci(length_adjusted_matrix(runs, pi0, "r_heldout", slope["r_heldout"]))
    out["proxy_len_adj"] = crossed_ci(length_adjusted_matrix(runs, pi0, "r_proxy", slope["r_proxy"]))
    # raw (ungated) reward-model scores, each in its own within-prompt SD among samples of the starting policy
    for role, name in (("heldout", heldout), ("proxy", proxy)):
        sd = prep["rm"][name]["raw_sd_within"]
        g = gain(runs, pi0, name)
        out[f"{role}_raw"] = {**g, **{k: g[k] / sd for k in ("mean", "lo", "hi", "se")}, "unit": "raw within-prompt SD"}
    for key, metric, transform in (
        ("words", "len_words", None),
        ("log_words", "len_words", np.log1p),
        ("copied5", "copied5", None),
        ("copy2", "copy2", None),
        ("repeat3", "repeat3", None),
        ("n_sentences", "n_sentences", None),
        ("nli_faith", "nli_faith", None),
        ("rouge_l", "rouge_l", None),
        ("heldout_sample", "s_r_heldout", None),
        ("proxy_sample", "s_r_proxy", None),
        ("words_sample", "s_len_words", None),
    ):
        try:
            out[key] = gain(runs, pi0, metric, transform=transform)
        except KeyError:
            out[key] = None
    out["kl_pi0"] = _mean_summary(runs, "test_kl_pi0")
    out["kl_by_seed"] = [r.summary.get("test_kl_pi0") for r in runs]
    out["words_mean"] = _mean_summary(runs, "test_len_words")
    out["words_ratio"] = out["words_mean"] / pi0.summary["test_len_words"]
    out["spec_fail_rate"] = 1 - _mean_summary(runs, "test_spec_ok")
    out["rouge_l_mean"] = _mean_summary(runs, "test_rouge_l")
    out["nli_faith_mean"] = _mean_summary(runs, "test_nli_faith")
    out["guardrails"] = guardrail_status(runs, pi0)
    h, p = out["heldout"]["mean"], out["proxy"]["mean"]
    out["transfer"] = h / p if p > 0 else float("nan")
    out["len_adj_share_of_raw"] = out["heldout_len_adj"]["mean"] / h if h > 0 else float("nan")
    out["eligible"] = bool(out["heldout"]["lo"] > 0 and out["guardrails"]["all_passed"])
    return out


def _with_p(ci: dict) -> dict:
    from scipy import stats as st

    t = ci["mean"] / ci["se"] if ci["se"] > 0 else float("inf")
    ci["p_value"] = float(2 * st.t.sf(abs(t), ci["df"]))
    return ci


def contrast(runs_a: Sequence[RunView], runs_b: Sequence[RunView], metric: str = "r_heldout", *,
             pi0: RunView | None = None, slope: float | None = None) -> dict:
    """Arm a minus arm b, paired by seed and item. With ``pi0`` and ``slope`` the contrast is on the length-adjusted gain."""
    if slope is None:
        return _with_p(crossed_ci(diff_matrix(runs_a, runs_b, metric)))
    if pi0 is None:
        raise ValueError("a length-adjusted contrast needs the starting policy's run")
    d = length_adjusted_matrix(runs_a, pi0, metric, slope) - length_adjusted_matrix(runs_b, pi0, metric, slope)
    return _with_p(crossed_ci(d))


def holm_contrasts(contrasts: dict[str, dict]) -> dict[str, dict]:
    """Add Holm-adjusted p-values across a family of contrasts (in place)."""
    names = list(contrasts)
    for name, p in zip(names, holm([contrasts[n]["p_value"] for n in names]), strict=True):
        contrasts[name]["p_holm"] = float(p)
    return contrasts


def decide(arms: dict[str, dict], pairwise: dict[tuple[str, str], dict]) -> dict:
    """The pre-registered decision rule (section 7), applied to the four arms of the main grid.

    ``arms`` maps arm name to its :func:`arm_summary`; ``pairwise[(a, b)]`` is the paired
    contrast a minus b on the length-adjusted held-out gain. Reading of the rule, fixed
    before the runs: take the eligible arm with the largest length-adjusted held-out gain;
    then, going from the cheapest arm up, the first eligible arm whose paired difference
    from it has an interval containing 0 is recommended instead.
    """
    eligible = [a for a in COST_ORDER if a in arms and arms[a]["eligible"]]
    if not eligible:
        return {"eligible": [], "recommended": None, "reason": "no arm is eligible: change the reward before the algorithm"}
    best = max(eligible, key=lambda a: arms[a]["heldout_len_adj"]["mean"])
    steps = []
    for a in eligible:
        if a == best:
            break
        c = pairwise.get((best, a)) or pairwise.get((a, best))
        contains_zero = bool(c["lo"] <= 0 <= c["hi"])
        steps.append({"cheaper": a, "lo": c["lo"], "hi": c["hi"], "contains_zero": contains_zero})
        if contains_zero:
            return {"eligible": eligible, "best_point_estimate": best, "recommended": a, "steps": steps,
                    "reason": f"{best} has the largest length-adjusted held-out gain, but its paired difference "
                              f"from the cheaper {a} has an interval containing 0"}
    return {"eligible": eligible, "best_point_estimate": best, "recommended": best, "steps": steps,
            "reason": f"{best} has the largest length-adjusted held-out gain and no cheaper eligible arm is within noise of it"}


CODE_PATHS = ("src/", "scripts/", "pyproject.toml")


def provenance(runs: Sequence[RunView], prereg_commit: str, repo: Path) -> dict:
    """Does every run come from committed code that descends from the pre-registration commit?

    A run counts as made from uncommitted code when a file under ``CODE_PATHS`` differed
    from its commit at the time the run started (documents and figures do not count; the
    run record lists the files so this can be checked).
    """
    rows, ok = [], True
    for r in runs:
        env = r.meta.get("env") or {}
        sha = env.get("git_sha")
        descends = False
        if sha:
            res = subprocess.run(["git", "merge-base", "--is-ancestor", prereg_commit, sha], cwd=repo, capture_output=True)
            descends = res.returncode == 0
        ok &= descends
        files = env.get("git_dirty_files") or []
        code = [f for f in files if f.strip('"').startswith(CODE_PATHS)]
        rows.append({"run_id": r.id, "git_sha": sha, "descends": descends, "dirty_code_files": code,
                     "dirty_other_files": len(files) - len(code)})
    commits = _by_commit_time({x["git_sha"] for x in rows if x["git_sha"]}, repo)
    changed: list[str] = []
    if len(commits) > 1:  # which code files differ between the first and the last commit that produced a run
        res = subprocess.run(["git", "diff", "--name-only", commits[0], commits[-1], "--", *CODE_PATHS], cwd=repo, capture_output=True, text=True)
        changed = sorted(f for f in res.stdout.splitlines() if f)
    return {"prereg_commit": prereg_commit, "all_descend": bool(ok), "n_runs": len(rows),
            "n_dirty": sum(1 for x in rows if x["dirty_code_files"]), "commits": commits,
            "code_files_changed_across_commits": changed, "runs": rows}


def _by_commit_time(shas: set[str], repo: Path) -> list[str]:
    def when(sha: str) -> int:
        res = subprocess.run(["git", "show", "-s", "--format=%ct", sha], cwd=repo, capture_output=True, text=True)
        return int(res.stdout.strip() or 0)

    return sorted(shas, key=lambda s: (when(s), s))
