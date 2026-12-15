"""Project 1 pipeline: score human-rated summaries with every grader, then ask what each grader is worth.

    python scripts/p1_run.py score       # cheap graders and both reward models on all 1,400 rated summaries
    python scripts/p1_run.py judge       # local LLM judges on the held-out half (frozen after a 10-dialogue pilot)
    python scripts/p1_run.py validate    # validity tables, admission rule, go/no-go for Project 2
    python scripts/p1_run.py probes      # known damage, invariances, and what an optimizer would prefer
    python scripts/p1_run.py scorecard   # systems x test set, with the format gate
    python scripts/p1_run.py raters      # what the three annotators agree on, and what they reward

Scores are cached per (grader, text), so adding a grader later computes only that grader.
Results go to runs/p1/*.json; nothing here trains a model.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from openeval import data, metaeval
from openeval.graders.base import Item, score_all
from openeval.hf import MODELS, set_threads
from openeval.paths import CACHE_DIR, RUNS_DIR
from runlab.cache import Cache

P1_DIR = RUNS_DIR / "p1"
SCORES = P1_DIR / "dse_scores.json"
JUDGE_SCORES = P1_DIR / "dse_judge_scores.json"
JUDGE_NAMES = {"judge_qwen15": "judge_large", "judge_qwen05": "judge_small"}


def dump(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def rated_items(rows) -> list[Item]:
    return [Item(source=r.source, output=r.output, reference=r.reference, item_id=r.item_id) for r in rows]


def half_of(rows) -> np.ndarray:
    half_a, _ = data.dse_halves()
    return np.array(["A" if r.input_id in half_a else "B" for r in rows])


# ----------------------------------------------------------------------------- score
def stage_score(args) -> None:
    from openeval.graders.embed import EmbeddingSimilarityGrader
    from openeval.graders.lexical import HeuristicGrader, RougeGrader
    from openeval.graders.nli import NLICoverageGrader, NLIFaithfulnessGrader
    from openeval.graders.reward_model import RewardModelGrader, load_registered

    rows = data.load_dialsummeval()
    items = rated_items(rows)
    cache = Cache(CACHE_DIR)
    graders = [
        RougeGrader(),
        HeuristicGrader(),
        NLIFaithfulnessGrader(),
        NLIFaithfulnessGrader(name="nliwin", granularity="window"),
        NLICoverageGrader(),
        EmbeddingSimilarityGrader(),
        RewardModelGrader(load_registered("rm_A"), "rm_A"),
        RewardModelGrader(load_registered("rm_B"), "rm_B"),
    ]
    for extra in args.extra_rm:
        graders.append(RewardModelGrader(load_registered(extra), extra))
    timing = {}
    columns: dict[str, list[float]] = {}
    for g in graders:
        t0 = time.time()
        scored = score_all([g], items, cache)
        timing[g.name] = round(time.time() - t0, 1)
        for m in g.metrics:
            columns[m] = [row[m] for row in scored]
        g.close()
        print(f"{g.name:10s} {timing[g.name]:7.1f}s  {', '.join(g.metrics)}", flush=True)
    half = half_of(rows)
    # Out-of-half reward-model scores: each summary is scored by the model that never saw its dialogue.
    for head in ("consistency", "relevance", "form", "overall"):
        a, b = np.array(columns[f"rm_A_{head}"]), np.array(columns[f"rm_B_{head}"])
        columns[f"rm_oof_{head}"] = np.where(half == "B", a, b).tolist()
    dump(SCORES, {
        "item_id": [r.item_id for r in rows],
        "half": half.tolist(),
        "columns": columns,
        "timing_s": timing,
        "cache": cache.summary(),
    })
    print(f"written {SCORES}; cache: {cache.summary()}")


def load_scores() -> tuple[list, dict[str, np.ndarray], np.ndarray]:
    rows = list(data.load_dialsummeval())
    stored = json.loads(SCORES.read_text())
    if stored["item_id"] != [r.item_id for r in rows]:
        raise RuntimeError("stored scores are not aligned with the rated data; re-run the score stage")
    columns = {k: np.array(v, dtype=float) for k, v in stored["columns"].items()}
    if JUDGE_SCORES.exists():
        for k, v in json.loads(JUDGE_SCORES.read_text())["columns"].items():
            columns[k] = np.array([np.nan if x is None else x for x in v], dtype=float)
    return rows, columns, np.array(stored["half"])


# ----------------------------------------------------------------------------- judge
def stage_judge(args) -> None:
    from openeval.graders.llm_judge import HFLogitJudge

    rows = list(data.load_dialsummeval())
    half = half_of(rows)
    pilot_ids = data.dse_pilot()
    neural = np.array([r.system in data.DSE_NEURAL9 for r in rows])
    pilot_idx = [i for i, r in enumerate(rows) if r.input_id in pilot_ids and neural[i]]
    eval_idx = [i for i in range(len(rows)) if half[i] == "B" and neural[i]]
    cache = Cache(CACHE_DIR)
    out = {"columns": {}, "pilot": {}, "timing_s": {}, "n_pilot": len(pilot_idx), "n_eval": len(eval_idx)}
    g_all = np.array([r.input_id for r in rows])
    for name in args.judges:
        # Answer format is chosen on the pilot dialogues (half A) and frozen before the held-out half is scored.
        pilot_rows = [rows[i] for i in pilot_idx]
        best, trials = None, {}
        for prefill in ("", "Score: "):
            judge = HFLogitJudge(MODELS[JUDGE_NAMES[name]], name=name, prefill=prefill)
            scored = score_all([judge], rated_items(pilot_rows), cache)
            judge.close()
            mass = float(np.mean([s[f"{name}_mass"] for s in scored]))
            agree = float(np.mean([
                metaeval.within_corr(
                    np.array([s[f"{name}_{dim}"] for s in scored]),
                    metaeval.human_target(pilot_rows, dim),
                    g_all[pilot_idx],
                )
                for dim in ("consistency", "relevance")
            ]))
            trials[prefill] = {"mass": mass, "within_corr_mean": agree}
            if mass >= 0.9 and (best is None or agree > trials[best]["within_corr_mean"]):
                best = prefill
        if best is None:
            best = max(trials, key=lambda p: trials[p]["mass"])
        out["pilot"][name] = {"trials": trials, "chosen_prefill": best}
        print(f"{name}: pilot {trials} -> prefill {best!r}", flush=True)
        judge = HFLogitJudge(MODELS[JUDGE_NAMES[name]], name=name, prefill=best)
        t0 = time.time()
        scored = score_all([judge], rated_items([rows[i] for i in eval_idx]), cache)
        judge.close()
        out["timing_s"][name] = round(time.time() - t0, 1)
        for m in judge.metrics:
            col = [None] * len(rows)
            for i, s in zip(eval_idx, scored, strict=True):
                col[i] = s[m]
            out["columns"][m] = col
        print(f"{name}: {len(eval_idx)} summaries in {out['timing_s'][name]}s", flush=True)
        dump(JUDGE_SCORES, out)
    print(f"written {JUDGE_SCORES}")


# ----------------------------------------------------------------------------- validate
MAIN_METRICS = ["rouge_l", "emb_ref_sim", "nlicov_ref_cov", "nli_faith", "nliwin_faith", "rm_oof_consistency",
                "rm_oof_relevance", "rm_oof_overall", "rm_oof_form"]


def stage_validate(args) -> None:
    rows, columns, half = load_scores()
    n_boot = args.n_boot
    out: dict = {"n_boot": n_boot}

    # Table 1: every summary scored out of sample, all 100 dialogues, nine pretrained abstractive systems.
    scores = {m: columns[m] for m in MAIN_METRICS if m in columns}
    t0 = time.time()
    table = metaeval.validity_table(rows, scores, n_boot=n_boot)
    out["table_all"] = table
    out["admission_all"] = metaeval.admission(table)
    out["compare_content"] = _jsonable_compare(metaeval.compare_metrics(rows, scores, "content", n_boot=n_boot))
    print(f"validity table: {len(table)} rows in {time.time() - t0:.0f}s", flush=True)

    # Table 2: the held-out half only, where the LLM judges were run, with rm_A (never saw half B).
    mask_b = half == "B"
    rows_b = [r for r, m in zip(rows, mask_b, strict=True) if m]
    names_b = ["rouge_l", "nli_faith", "rm_A_consistency", "rm_A_relevance", "rm_A_overall"]
    names_b += [k for k in columns if k.startswith("judge_") and not k.endswith(("_mass", "_tokens"))]
    scores_b = {m: columns[m][mask_b] for m in names_b if m in columns}
    out["table_half_b"] = metaeval.validity_table(rows_b, scores_b, n_boot=n_boot)
    out["admission_half_b"] = metaeval.admission(out["table_half_b"])
    mass = {k: float(np.nanmean(columns[k][mask_b])) for k in columns if k.endswith("_mass")}
    out["judge_answer_mass"] = mass

    # Go/no-go 1 for Project 2: each reward model on the half it was not fitted to, target content.
    gates = {}
    for name, h in (("rm_A", "B"), ("rm_B", "A")):
        m = half == h
        sub = [r for r, keep in zip(rows, m, strict=True) if keep]
        t = metaeval.validity_table(sub, {f"{name}_overall": columns[f"{name}_overall"][m]}, targets=("content",), n_boot=n_boot)
        row = next(r for r in t if r["metric"] == f"{name}_overall")
        base = next(r for r in t if r["metric"] == "base_surface")
        acc = metaeval.loo_pairwise_accuracy(sub, columns[f"{name}_overall"][m], "content", systems=data.DSE_NEURAL9, n_boot=min(n_boot, 1000))
        gates[name] = {
            "validated_on_half": h,
            "partial": row["partial"], "partial_lo": row["partial_lo"], "partial_hi": row["partial_hi"],
            "plain": row["plain"], "human_partial": row["human_partial"], "human_plain": row["human_plain"],
            "k_star": row["k_star"], "surface_partial": base["partial"], "surface_plain": base["plain"],
            "pair_acc": acc["acc"], "pair_human_acc": acc["human_acc"],
            "passed": bool(row["partial_lo"] > 0 and row["partial"] > base["partial"]),
        }
    out["go_no_go_reward_models"] = gates

    # What do graders and humans do with length and copying? (all 14 systems, pooled, descriptive)
    cov = {"log_words": metaeval.length_covariate(rows), "copied5": columns["copied5"]}
    bias_metrics = {m: columns[m] for m in ("rouge_l", "nli_faith", "rm_oof_overall", "rm_oof_consistency", "rm_oof_relevance") if m in columns}
    out["bias_all_systems"] = metaeval.bias_table(rows, bias_metrics, cov, target="content")
    dump(P1_DIR / "validity.json", out)

    cols = ["metric", "target", ("partial", "partial r"), ("partial_lo", "lo"), ("partial_hi", "hi"), ("plain", "plain r"),
            ("human_partial", "human partial"), ("k_star", "k*"), ("pair_acc", "pair acc"), ("pooled_r", "pooled r")]
    for target in ("consistency", "relevance", "content"):
        print(f"\n## target: {target} (nine pretrained abstractive systems, within dialogue)")
        print(metaeval.as_markdown([r for r in table if r["target"] == target], cols))
    print("\n## held-out half (judges)")
    print(metaeval.as_markdown([r for r in out["table_half_b"] if r["target"] in ("consistency", "relevance")], cols))
    print("\ngo/no-go:", json.dumps(gates, indent=1, default=float))


def _jsonable_compare(res: dict) -> dict:
    out = dict(res)
    out["diff"] = [{"a": a, "b": b, **v} for (a, b), v in res["diff"].items()]
    return out


# ----------------------------------------------------------------------------- raters
def stage_raters(args) -> None:
    """The rater card: how the three annotators use the scale, what they agree on, what they reward."""
    rows = list(data.load_dialsummeval())
    g = np.array([r.input_id for r in rows])
    w = metaeval.length_covariate(rows)
    neural = metaeval.subset_mask(rows, data.DSE_NEURAL9)
    card: dict = {"per_rater": {}, "agreement": {}, "length": {}, "systems": {}}
    for dim in data.DIMENSIONS:
        H = metaeval.rater_matrix(rows, dim)
        card["per_rater"][dim] = [
            {"rater": j, "mean": float(H[:, j].mean()), "sd": float(H[:, j].std()), "share_of_5": float((H[:, j] == 5).mean()),
             "length_slope_within": float(metaeval.within_corr(H[:, j], w, g))}
            for j in range(H.shape[1])
        ]
        pairs = [(a, b) for a in range(H.shape[1]) for b in range(a + 1, H.shape[1])]
        card["agreement"][dim] = {
            "pooled_all_systems": float(np.mean([np.corrcoef(H[:, a], H[:, b])[0, 1] for a, b in pairs])),
            "within_dialogue_all": float(np.mean([metaeval.within_corr(H[:, a], H[:, b], g) for a, b in pairs])),
            "within_dialogue_neural9": float(np.mean([metaeval.within_corr(H[neural, a], H[neural, b], g[neural]) for a, b in pairs])),
        }
    for target in data.TARGETS:
        y = metaeval.human_target(rows, target)
        card["length"][target] = {
            "within_dialogue_all": float(metaeval.within_corr(y, w, g)),
            "within_dialogue_neural9": float(metaeval.within_corr(y[neural], w[neural], g[neural])),
        }
    for system in data.DSE_SYSTEMS:
        m = metaeval.subset_mask(rows, [system])
        card["systems"][system] = {
            **{t: float(metaeval.human_target(rows, t)[m].mean()) for t in data.TARGETS},
            "words": float(np.mean([len(r.output.split()) for r, keep in zip(rows, m, strict=True) if keep])),
        }
    # Released labels versus corrected labels: what the exchanged columns of the third annotator cost.
    raw = list(data.load_dialsummeval(fix_labels=False))
    card["label_correction"] = {}
    for dim in ("consistency", "relevance"):
        Hc, Hr = metaeval.rater_matrix(rows, dim), metaeval.rater_matrix(raw, dim)
        card["label_correction"][dim] = {
            "pooled_pairwise_r_released": [float(np.corrcoef(Hr[:, a], Hr[:, b])[0, 1]) for a, b in ((0, 1), (0, 2), (1, 2))],
            "pooled_pairwise_r_corrected": [float(np.corrcoef(Hc[:, a], Hc[:, b])[0, 1]) for a, b in ((0, 1), (0, 2), (1, 2))],
        }
    dump(P1_DIR / "raters.json", card)
    print(json.dumps(card["agreement"], indent=1))
    print(json.dumps(card["length"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "judge", "validate", "raters"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--judges", nargs="+", default=["judge_qwen15", "judge_qwen05"])
    ap.add_argument("--extra-rm", nargs="*", default=[])
    args = ap.parse_args()
    set_threads()
    {"score": stage_score, "judge": stage_judge, "validate": stage_validate, "raters": stage_raters}[args.stage](args)


if __name__ == "__main__":
    main()
