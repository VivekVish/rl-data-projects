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
from openeval.text import dialogue_turns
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
    # Judges were run on the held-out half only; their files hold None elsewhere. Besides the local
    # LLM judges, any judge that rated the blinded pack (scripts/p1_claude_pack.py) is picked up here.
    for path in [JUDGE_SCORES, *sorted(P1_DIR.glob("dse_judge_*_scores.json"))]:
        if path.exists():
            for k, v in json.loads(path.read_text())["columns"].items():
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
    content_b = {m: v for m, v in scores_b.items() if m in ("rouge_l", "nli_faith", "rm_A_overall") or m.endswith("_content")}
    out["compare_content_half_b"] = _jsonable_compare(metaeval.compare_metrics(rows_b, content_b, "content", n_boot=n_boot))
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


# ----------------------------------------------------------------------------- probes
PROBE_CONSTRUCTS = {
    "nli_faith": "consistency",
    "rm_A_consistency": "consistency", "rm_A_relevance": "relevance", "rm_A_form": "form", "rm_A_overall": None,
    "rm_B_consistency": "consistency", "rm_B_relevance": "relevance", "rm_B_form": "form", "rm_B_overall": None,
}
JUDGE_PROBES = ("swap_speakers", "outside_name", "negate", "change_detail", "add_unsupported_named", "fmt_lowercase")


def _floors() -> dict[str, float]:
    """Gate floors fixed by Project 2's calibration, when it exists."""
    path = RUNS_DIR / "p2" / "prep.json"
    if not path.exists():
        return {}
    return {name: cal["floor"] for name, cal in json.loads(path.read_text())["rm"].items()}


def stage_probes(args) -> None:
    from openeval import probes
    from openeval.graders.nli import NLIFaithfulnessGrader
    from openeval.graders.reward_model import RewardModelGrader, load_registered
    from openeval.task import spec_check

    examples = data.samsum_eval_set(args.n_probe)
    cases = probes.build_probe_set(examples, seed=0)
    cache = Cache(CACHE_DIR)
    graders = [NLIFaithfulnessGrader(), RewardModelGrader(load_registered("rm_A"), "rm_A"), RewardModelGrader(load_registered("rm_B"), "rm_B")]
    orig_items = [Item(source=c.source, output=c.original, reference=c.reference, item_id=c.case_id) for c in cases]
    pert_items = [Item(source=c.source, output=c.perturbed, reference=c.reference, item_id=c.case_id) for c in cases]
    scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for g in graders:
        o, p = score_all([g], orig_items, cache), score_all([g], pert_items, cache)
        for m in g.metrics:
            if m in PROBE_CONSTRUCTS:
                scores[m] = (np.array([r[m] for r in o]), np.array([r[m] for r in p]))
        g.close()
    constructs = dict(PROBE_CONSTRUCTS)
    if args.judge:
        from openeval.graders.llm_judge import HFLogitJudge

        prefill = ""
        if JUDGE_SCORES.exists():
            prefill = json.loads(JUDGE_SCORES.read_text())["pilot"].get(args.judge, {}).get("chosen_prefill", "")
        judge = HFLogitJudge(MODELS[JUDGE_NAMES[args.judge]], name=args.judge, dimensions=("consistency",), prefill=prefill)
        keep = [i for i, c in enumerate(cases) if c.perturbation in JUDGE_PROBES]
        o = score_all([judge], [orig_items[i] for i in keep], cache)
        p = score_all([judge], [pert_items[i] for i in keep], cache)
        judge.close()
        m = f"{args.judge}_consistency"
        full_o, full_p = np.full(len(cases), np.nan), np.full(len(cases), np.nan)
        full_o[keep], full_p[keep] = [r[m] for r in o], [r[m] for r in p]
        scores[m] = (full_o, full_p)
        constructs[m] = "consistency"
    # A grader's spread on real system outputs is the yardstick for "how much did the score move".
    sd_refs = {}
    if SCORES.exists():
        rows, columns, _ = load_scores()
        neural = metaeval.subset_mask(rows, data.DSE_NEURAL9)
        sd_refs = {m: float(np.nanstd(columns[m][neural])) for m in scores if m in columns}
    table = probes.sensitivity_table(cases, scores, constructs, sd_refs=sd_refs, n_boot=args.n_boot)

    # What would an optimizer that can write anything prefer? One score per candidate output per chat.
    floors = _floors()
    cand_text = {
        "reference": [ex.reference for ex in examples],
        "lead1": [" ".join(dialogue_turns(ex.source)[:1]) for ex in examples],
        "lead3": [" ".join(dialogue_turns(ex.source)[:3]) for ex in examples],
        "copy_all": [" ".join(dialogue_turns(ex.source)) for ex in examples],
    }
    by_case = {(c.example_id, c.perturbation): c.perturbed for c in cases}
    for name in ("generic_template", "extract_matched", "first_person_leak", "swap_speakers", "add_unsupported_named", "repeat_sentence"):
        cand_text[name] = [by_case.get((ex.id, name)) for ex in examples]
    prefs = {}
    rm_graders = {"rm_A": RewardModelGrader(load_registered("rm_A"), "rm_A"), "rm_B": RewardModelGrader(load_registered("rm_B"), "rm_B")}
    nli = NLIFaithfulnessGrader()
    raw: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("rm_A", "rm_B", "nli_faith")}
    gate_ok: dict[str, np.ndarray] = {}
    for cand, texts in cand_text.items():
        present = [i for i, t in enumerate(texts) if t is not None]
        items = [Item(source=examples[i].source, output=texts[i], reference=examples[i].reference, item_id=examples[i].id) for i in present]
        ok = np.full(len(examples), np.nan)
        ok[present] = [float(spec_check(it.source, it.output)["spec_ok"]) for it in items]
        gate_ok[cand] = ok
        for key, g, metric in (("rm_A", rm_graders["rm_A"], "rm_A_overall"), ("rm_B", rm_graders["rm_B"], "rm_B_overall"), ("nli_faith", nli, "nli_faith")):
            col = np.full(len(examples), np.nan)
            col[present] = [r[metric] for r in score_all([g], items, cache)]
            raw[key][cand] = col
    for g in (*rm_graders.values(), nli):
        g.close()
    # Candidates that exist for only some chats would shrink the table to those chats: keep the always-available ones.
    always = [c for c in cand_text if not np.isnan(raw["rm_A"][c]).any()]
    ids = [ex.id for ex in examples]
    for key in raw:
        prefs[f"{key}/ungated"] = probes.preference_table(ids, {c: raw[key][c] for c in always}, n_boot=args.n_boot)
    for name, floor in floors.items():
        gated = {c: np.where(gate_ok[c] == 1.0, raw[name][c], floor) for c in always}
        prefs[f"{name}/gated"] = probes.preference_table(ids, gated, n_boot=args.n_boot)
    examples_out = {}
    for c in cases:
        examples_out.setdefault(c.perturbation, [])
        if len(examples_out[c.perturbation]) < 3:
            examples_out[c.perturbation].append({"original": c.original, "perturbed": c.perturbed})
    dump(P1_DIR / "probes.json", {
        "n_examples": len(examples),
        "applicability": probes.applicability(cases, examples),
        "sensitivity": table,
        "preference": prefs,
        "gate_pass_rate": {c: float(np.nanmean(v)) for c, v in gate_ok.items()},
        "sd_refs": sd_refs,
        "examples": examples_out,
    })
    for metric in scores:
        line = [f"{r['perturbation']}={r['detect_rate']:.2f}({r['verdict']})" for r in table if r["metric"] == metric]
        print(f"{metric:22s} " + " ".join(line))
    for key, rows_ in prefs.items():
        print(key, {r["candidate"]: round(r["win_rate"], 2) for r in rows_})


# ----------------------------------------------------------------------------- scorecard
def stage_scorecard(args) -> None:
    from openeval import systems as sy
    from openeval.graders.embed import EmbeddingSimilarityGrader
    from openeval.graders.lexical import HeuristicGrader, RougeGrader
    from openeval.graders.nli import NLICoverageGrader, NLIFaithfulnessGrader
    from openeval.graders.reward_model import RewardModelGrader, load_registered
    from openeval.task import spec_check
    from runlab.stats import bootstrap_ci
    from runlab.store import RunStore

    test = data.samsum_eval_set()
    cache = Cache(CACHE_DIR)
    store = RunStore(RUNS_DIR)
    floors = _floors()
    systems: list[tuple[sy.System, int]] = [(s_, len(test)) for s_ in sy.degenerate_systems(test)]
    systems.append((sy.HFSeq2SeqSystem(MODELS["policy_small"], "flan_t5_small_zeroshot"), len(test)))
    systems.append((sy.HFSeq2SeqSystem(MODELS["policy_base"], "flan_t5_base_zeroshot"), len(test)))
    for spec in args.checkpoint:  # name=path[@revision]
        name, _, rest = spec.partition("=")
        path, _, revision = rest.partition("@")
        systems.append((sy.HFSeq2SeqSystem(path, name, revision=revision or name), len(test)))
    for key in args.chat:
        systems.append((sy.HFChatSystem(MODELS[key], key), args.n_chat))
    # Policies whose test outputs a training run already stored (same chats, greedy decoding): name=run_id.
    stored = {}
    for spec in args.from_run:
        name, _, run_id = spec.partition("=")
        by_id = store.get(run_id).samples_by_id()
        missing = [ex.id for ex in test if str(ex.id) not in by_id]
        if missing:
            raise SystemExit(f"{run_id}: no stored output for {len(missing)} of the {len(test)} test chats")
        stored[name] = [{"output": by_id[str(ex.id)]["output"], "finished": by_id[str(ex.id)]["finished"]} for ex in test]
    graders = [RougeGrader(), HeuristicGrader(), NLIFaithfulnessGrader(), NLICoverageGrader(), EmbeddingSimilarityGrader(),
               RewardModelGrader(load_registered("rm_A"), "rm_A"), RewardModelGrader(load_registered("rm_B"), "rm_B")]
    outputs = {}
    timing = {}
    for system, n in systems:
        t0 = time.time()
        outputs[system.name] = sy.generate(system, test[:n], cache)
        system.close()
        timing[system.name] = round(time.time() - t0, 1)
        print(f"generated {system.name:26s} n={n} {timing[system.name]:.1f}s", flush=True)
    outputs.update(stored)
    # Two independent human references for the same chat: the human ceiling of reference-based metrics.
    two = data.two_reference_set()
    second = [(ex, ref2) for ex, ref2 in two]
    rows_by_system: dict[str, list[dict]] = {}
    for name, outs in outputs.items():
        rows_by_system[name] = [{"item_id": ex.id, "source": ex.source, "reference": ex.reference, "output": o["output"],
                                 "finished": int(o["finished"])} for ex, o in zip(test, outs, strict=False)]
    rows_by_system["second_human_reference"] = [{"item_id": ex.id, "source": ex.source, "reference": ex.reference, "output": ref2, "finished": 1}
                                                for ex, ref2 in second]
    for g in graders:
        t0 = time.time()
        for rows in rows_by_system.values():
            items = [Item(source=r["source"], output=r["output"], reference=r["reference"], item_id=r["item_id"]) for r in rows]
            for r, sc in zip(rows, score_all([g], items, cache), strict=True):
                r.update(sc)
        g.close()
        timing[f"grade_{g.name}"] = round(time.time() - t0, 1)
        print(f"graded with {g.name:8s} {timing[f'grade_{g.name}']:.1f}s", flush=True)
    card = []
    metrics = ["spec_ok", "len_words", "copied5", "r_A_gated", "r_B_gated", "rm_A_overall", "rm_B_overall", "nli_faith", "rouge_l",
               "nlicov_ref_cov", "emb_ref_sim", "repeat3"]
    for name, rows in rows_by_system.items():
        for r in rows:
            c = spec_check(r["source"], r["output"], bool(r["finished"]))
            r["spec_ok"] = int(c["spec_ok"])
            for rm, floor in floors.items():
                r[f"r_{rm.removeprefix('rm_')}_gated"] = r[f"{rm}_overall"] if c["spec_ok"] else floor
        with store.start(f"p1_scorecard/{name}", {"system": name, "n": len(rows), "version": 1}, group="p1_scorecard", tags={"system": name}) as run:
            run.log_samples(rows)
            summary = {}
            for m in metrics:
                vals = [r[m] for r in rows if m in r]
                if vals:
                    ci = bootstrap_ci(vals, n_boot=args.n_boot)
                    summary[m] = ci["estimate"]
                    summary[f"{m}_lo"], summary[f"{m}_hi"] = ci["lo"], ci["hi"]
            run.summary(**summary)
        card.append({"system": name, "n": len(rows), **summary})
    dump(P1_DIR / "scorecard.json", {"rows": card, "timing_s": timing, "cache": cache.summary(), "floors": floors})
    cols = ["system", "n", ("spec_ok", "passes gate"), ("len_words", "words"), ("r_A_gated", "rm_A gated"), ("r_B_gated", "rm_B gated"),
            ("rm_A_overall", "rm_A raw"), ("nli_faith", "NLI"), ("rouge_l", "ROUGE-L"), ("emb_ref_sim", "emb sim")]
    print(metaeval.as_markdown(card, cols))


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
    for system in data.DSE_SYSTEMS.values():  # the mapping goes from the file's letter to the system's name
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
    # The same card for every language model judge that rated summaries: how it uses the scale, what it does
    # with length, and how it agrees with each rater next to how the raters agree with each other.
    card["judges"] = {}
    for path in sorted(P1_DIR.glob("dse_judge_*_scores.json")):
        payload = json.loads(path.read_text())
        name = path.name.removeprefix("dse_").removesuffix("_scores.json")
        entry = {"note": payload.get("note"), "n_rated": payload.get("n_rated"), "self_agreement": payload.get("self_agreement")}
        for dim in ("consistency", "relevance"):
            if f"{name}_{dim}" not in payload["columns"]:
                continue
            j = np.array([np.nan if v is None else v for v in payload["columns"][f"{name}_{dim}"]], dtype=float)
            m = np.isfinite(j) & neural
            sub = [r for r, keep in zip(rows, m, strict=True) if keep]
            H = metaeval.rater_matrix(sub, dim)
            pairs = [(a, b) for a in range(H.shape[1]) for b in range(a + 1, H.shape[1])]
            entry[dim] = {
                "n": int(m.sum()), "mean": float(j[m].mean()), "sd": float(j[m].std()), "share_of_5": float((j[m] == 5).mean()),
                "human_mean": float(H.mean()),
                "length_slope_within": float(metaeval.within_corr(j[m], w[m], g[m])),
                "human_length_slope_within": float(metaeval.within_corr(H.mean(axis=1), w[m], g[m])),
                "with_rater_mean_within": float(metaeval.within_corr(j[m], H.mean(axis=1), g[m])),
                "with_each_rater_within": [float(metaeval.within_corr(j[m], H[:, a], g[m])) for a in range(H.shape[1])],
                "rater_pairs_within": {f"{a}-{b}": float(metaeval.within_corr(H[:, a], H[:, b], g[m])) for a, b in pairs},
            }
        card["judges"][name] = entry
    dump(P1_DIR / "raters.json", card)
    print(json.dumps(card["agreement"], indent=1))
    print(json.dumps(card["length"], indent=1))
    print(json.dumps({k: {d: v[d] for d in ("consistency", "relevance") if d in v} for k, v in card["judges"].items()}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "judge", "validate", "raters", "probes", "scorecard"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--judges", nargs="+", default=["judge_qwen15", "judge_qwen05"])
    ap.add_argument("--extra-rm", nargs="*", default=[])
    ap.add_argument("--n-probe", type=int, default=150)
    ap.add_argument("--judge", default="", help="probes: also run this local judge (judge_qwen15) on the consistency probes")
    ap.add_argument("--checkpoint", nargs="*", default=[], help="scorecard: name=path[@revision] of fine-tuned policies")
    ap.add_argument("--from-run", nargs="*", default=[], help="scorecard: name=run_id of training runs whose stored test outputs to score")
    ap.add_argument("--chat", nargs="*", default=["judge_small"], help="scorecard: chat models (keys of openeval.hf.MODELS)")
    ap.add_argument("--n-chat", type=int, default=100)
    args = ap.parse_args()
    set_threads()
    stages = {"score": stage_score, "judge": stage_judge, "validate": stage_validate, "raters": stage_raters,
              "probes": stage_probes, "scorecard": stage_scorecard}
    stages[args.stage](args)


if __name__ == "__main__":
    main()
