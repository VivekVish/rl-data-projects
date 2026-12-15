"""Tests for runlab.label, runlab.report and runlab.cli on small synthetic stores.

The store has two arms (``base`` and ``treat``) x two seeds x 12 items. ``treat`` adds 0.3 to
``score`` on every item (with item noise far smaller than that), so the difference is planted
and must come out "up"; ``len_words`` is identical across arms.
"""

from __future__ import annotations

import json
import math
import random
import re
import textwrap

import pytest
from click.testing import CliRunner

from runlab.cli import main
from runlab.label import label_loop, make_pack, read_labels, score_pack, wilson, write_pack
from runlab.report import build_report, write_report
from runlab.store import RunStore

N_ITEMS = 12
PLANTED = "<b>bold</b> & more"


def _write_run(store, arm, seed, *, curves=True, delta=0.0, status="completed", group="g"):
    rng = random.Random(f"{arm}:{seed}")
    run = store.start(f"g/method={arm}/seed={seed}", {"method": arm, "seed": seed}, group=group,
                      tags={"method": arm, "seed": seed})
    if curves:
        for step in range(5):
            run.log(step=step * 10, loss=2.0 - 0.2 * step - delta * step * 0.1, reward=0.1 * step + delta)
    rows = []
    for i in range(N_ITEMS):
        out = f"{arm} summary {i}"
        if i == 3 and arm == "treat":
            out = PLANTED
        rows.append({
            "item_id": f"it{i:02d}",
            "source": f"A: hello {i}\nB: bye {i}",
            "output": out,
            "score": 0.5 + 0.02 * i + delta + rng.uniform(-0.01, 0.01) + (0.2 if out == PLANTED else 0.0),
            "len_words": 10 + i,
        })
    run.log_samples(rows)
    run.summary(score=sum(r["score"] for r in rows) / N_ITEMS, len_words=15.5)
    if status == "completed":
        run.finish("completed")
    else:
        run.finish(status, error={"type": "RuntimeError", "message": "boom"})
    return run


@pytest.fixture
def store(tmp_path):
    s = RunStore(tmp_path / "runs")
    for seed in (0, 1):
        _write_run(s, "base", seed)
        _write_run(s, "treat", seed, delta=0.3)
    return s


# --------------------------------------------------------------------------- label
def _pairs(n, identical=()):
    out = []
    for i in range(n):
        same = i in identical
        out.append({"pair_id": f"p{i:03d}", "source": f"src {i}", "a_text": f"text a {i}",
                    "b_text": f" text a {i} " if same else f"text b {i}", "a_label": "rloo", "b_label": "pi0",
                    "meta": {"i": i}})
    return out


def test_make_pack_seeded_balanced_blind_and_drops_identical():
    pairs = _pairs(200, identical={5, 17})
    pack, key, info = make_pack(pairs, seed=7)
    assert info == {"n_pairs": 198, "n_dropped_identical": 2}
    assert "p005" not in key and "p017" not in key
    _, key2, _ = make_pack(list(reversed(pairs)), seed=7)
    assert key2 == key  # side depends on seed and pair id only, not on order
    assert make_pack(pairs, seed=7)[0] == pack
    first = sum(1 for v in key.values() if v["1"] == "rloo")
    assert 80 <= first <= 118  # roughly balanced
    assert make_pack(pairs, seed=8)[1] != key
    blob = json.dumps(pack)
    assert "rloo" not in blob and "pi0" not in blob and "meta" not in blob
    assert all(set(r) == {"pair_id", "source", "text_1", "text_2"} for r in pack)
    for row in pack:
        i = int(row["pair_id"][1:])
        a_side = "1" if key[row["pair_id"]]["1"] == "rloo" else "2"
        assert row[f"text_{a_side}"] == f"text a {i}"
        assert key[row["pair_id"]]["meta"] == {"i": i}
    assert [r["pair_id"] for r in pack] != sorted(r["pair_id"] for r in pack)  # shuffled


def test_score_pack_wilson_binomial_ties_unlabelled_and_strata():
    key = {f"p{i}": {"1": "rloo", "2": "pi0", "meta": None} for i in range(13)}
    key["p12"] = {"1": "pi0", "2": "rloo", "meta": None}
    key["other"] = {"1": "x", "2": "y", "meta": None}
    labels = [{"pair_id": f"p{i}", "choice": "1"} for i in range(6)]  # 6 wins
    labels += [{"pair_id": "p6", "choice": "2"}, {"pair_id": "p7", "choice": "2"}, {"pair_id": "p8", "choice": "2"}]
    labels += [{"pair_id": "p9", "choice": "tie"}, {"pair_id": "p12", "choice": "2"}]  # p12: rloo on side 2 wins
    labels += [{"pair_id": "other", "choice": "1"}]
    strata = {f"p{i}": ("short" if i < 5 else "long") for i in range(13)}
    res = score_pack(labels, key, target="rloo", strata=strata)
    assert (res["n"], res["wins"], res["losses"], res["ties"], res["n_unlabelled"]) == (11, 7, 3, 1, 2)
    assert res["win_rate"] == pytest.approx(0.7)
    assert res["tie_rate"] == pytest.approx(1 / 11)
    # Wilson 95% for 7 of 10, by hand: centre (0.7 + z^2/20) / (1 + z^2/10), z = 1.959964
    assert res["lo"] == pytest.approx(0.396778, abs=1e-6)
    assert res["hi"] == pytest.approx(0.892209, abs=1e-6)
    assert res["p_value"] == pytest.approx(352 / 1024)  # 2 * P(X >= 7), X ~ Bin(10, 0.5)
    assert res["by_stratum"]["short"] == {"n": 5, "wins": 5, "losses": 0, "ties": 0, "win_rate": 1.0}
    assert res["by_stratum"]["long"] == {"n": 6, "wins": 2, "losses": 3, "ties": 1, "win_rate": 0.4}
    pi0 = score_pack(labels, key, target="pi0")
    assert (pi0["wins"], pi0["losses"]) == (3, 7)
    empty = score_pack([], key, target="rloo")
    assert empty["n"] == 0 and math.isnan(empty["win_rate"]) and math.isnan(empty["p_value"])
    assert wilson(0, 0)[0] != wilson(0, 0)[0]


def test_write_pack_read_labels_last_wins(tmp_path):
    info = write_pack(tmp_path / "pack.jsonl", tmp_path / "key.json", _pairs(4), seed=1)
    assert info["n_pairs"] == 4
    assert len((tmp_path / "pack.jsonl").read_text().splitlines()) == 4
    assert set(json.loads((tmp_path / "key.json").read_text())) == {"p000", "p001", "p002", "p003"}
    lab = tmp_path / "labels.jsonl"
    lab.write_text('{"pair_id": "p000", "choice": "1"}\n{"pair_id": "p001", "choice": "tie"}\n'
                   '{"pair_id": "p000", "choice": "2"}\n{"pair_id": "p002", "choice": "bogus"}\n')
    assert read_labels(lab) == [{"pair_id": "p001", "choice": "tie"}, {"pair_id": "p000", "choice": "2"}]
    assert read_labels(tmp_path / "none.jsonl") == []


def test_label_loop_resumable_skip_and_quit(tmp_path):
    pack, _, _ = make_pack(_pairs(4), seed=3)
    path = tmp_path / "labels.jsonl"
    answers = iter(["1", "x", "s", "q"])
    shown: list[str] = []
    n = label_loop(pack, path, read=lambda _p: next(answers), write=shown.append, instruction="Pick the better one")
    assert n == 1
    assert "Pick the better one" in shown and "Please answer 1, 2, t, s or q." in shown
    assert pack[0]["text_1"] in shown and pack[0]["text_2"] in shown
    assert read_labels(path) == [{"pair_id": pack[0]["pair_id"], "choice": "1"}]
    answers = iter(["t", "2", "1"])  # skipped pair comes back first, then the rest
    n = label_loop(pack, path, read=lambda _p: next(answers), write=lambda _s: None)
    assert n == 3
    got = {r["pair_id"]: r["choice"] for r in read_labels(path)}
    assert got == {pack[0]["pair_id"]: "1", pack[1]["pair_id"]: "tie", pack[2]["pair_id"]: "2",
                   pack[3]["pair_id"]: "1"}
    assert label_loop(pack, path, read=lambda _p: pytest.fail("nothing left"), write=lambda _s: None) == 0


# --------------------------------------------------------------------------- report
SECTIONS = ("Read this first", "Arms versus baseline", "Forest plot", "Training curves", "Biggest movers",
            "Runs", "Reproduce")


def _report(store, **kw):
    args = dict(group="g", by="method", baseline="base", metrics=["score", "len_words"], curves=["loss", "reward"],
                notes="see <script>x</script>", generated_at="2026-12-15")
    args.update(kw)
    return build_report(store, **args)


def test_report_sections_verdicts_and_safety(store):
    page = _report(store)
    positions = [page.index(s) for s in SECTIONS]
    assert positions == sorted(positions)
    assert "treat" in page and "base" in page
    arms = page[page.index('id="arms"'):page.index('id="forest"')]
    score_row = re.search(r"<tr><td>score</td><td>(.*?)</td>", arms).group(1)
    len_row = re.search(r"<tr><td>len_words</td><td>(.*?)</td>", arms).group(1)
    assert ">up<" in score_row
    assert "no clear change" in len_row
    assert page.count("<svg") >= 2
    lower = page.lower()
    assert "<script" not in lower and "http://" not in lower and "https://" not in lower
    assert PLANTED not in page and "&lt;b&gt;bold&lt;/b&gt; &amp; more" in page
    assert "see &lt;script&gt;x&lt;/script&gt;" in page
    assert "generated 2026-12-15" in page and "4 runs (4 completed)" in page
    assert "prefers-color-scheme: dark" in page and "overflow-x: auto" in page
    assert "<details>" in page
    assert _report(store) == page  # reproducible


def test_report_names_every_commit_and_fills_metrics_from_samples(store):
    shas = {"base": "a" * 40, "treat": "b" * 40}
    for run in store.list(group="g"):
        meta = json.loads((run.dir / "run.json").read_text())
        meta["env"] = {"git_sha": shas[meta["tags"]["method"]], "git_dirty": meta["tags"]["seed"] == 1,
                       "git_dirty_files": ["README.md"] if meta["tags"]["seed"] == 1 else []}
        meta["summary"].pop("score")  # the summary no longer has the metric; the samples still do
        (run.dir / "run.json").write_text(json.dumps(meta))
    page = _report(store)
    header = page[:page.index('id="flags"')]
    assert "2 commits (aaaaaaaaa: 2 runs, bbbbbbbbb: 2 runs)" in header
    assert "2 of 4 runs started with uncommitted files" in header
    runs = page[page.index('id="runs"'):]
    assert "aaaaaaaaa (+1 uncommitted: README.md)" in runs and "bbbbbbbbb" in runs
    first = store.list(group="g")[0]
    mean = sum(r["score"] for r in first.samples()) / N_ITEMS
    row = runs[runs.index(first.id):]
    assert f"{mean:.3f}"[:5] in row[:row.index("</tr>")]


def test_report_flags_grouped_per_arm(tmp_path):
    s = RunStore(tmp_path / "runs")
    for seed in (0, 1, 2):
        _write_run(s, "base", seed)
        run = _write_run(s, "treat", seed, delta=0.3)
        with open(run.dir / "samples.jsonl", "a") as f:  # empty outputs on every item: alert
            for i in range(N_ITEMS):
                f.write(json.dumps({"item_id": f"it{i:02d}", "output": "", "score": 0.9, "len_words": 1}) + "\n")
    page = _report(s, curves=[])
    flags = page[page.index('id="flags"'):page.index('id="arms"')]
    assert "empty_outputs" in flags and "3 of 3 seeds" in flags and "sev-alert" in flags
    assert "No curves were requested." in page
    quiet = _report(RunStoreWithTwoArms(tmp_path / "q"))
    assert "No flags" in quiet[quiet.index('id="flags"'):quiet.index('id="arms"')]


def RunStoreWithTwoArms(root):  # noqa: N802 (reads like a constructor in the test above)
    s = RunStore(root)
    for seed in (0, 1):
        _write_run(s, "base", seed)
        _write_run(s, "treat", seed)
    return s


def test_report_degrades_without_curves_and_with_missing_seed(tmp_path):
    s = RunStore(tmp_path / "runs")
    for seed in (0, 1):
        _write_run(s, "base", seed, curves=False)
    _write_run(s, "treat", 0, curves=False, delta=0.3)
    _write_run(s, "treat", 1, curves=False, status="failed")
    page = _report(s, metrics=["score", "absent_metric"])
    assert "Curve &#x27;loss&#x27; was not found" in page
    assert "treat is missing seed 1" in page
    assert "absent_metric" in page and "absent from these runs" in page
    assert "4 runs (3 completed, 1 failed)" in page
    path = write_report(tmp_path / "out" / "r.html", s, group="g", by="method", baseline="base", metrics=["score"])
    assert path.read_text().startswith("<!DOCTYPE html>")
    with pytest.raises(ValueError, match="baseline arm"):
        _report(s, baseline="nope")


# --------------------------------------------------------------------------- cli
def _cli(store, *args, input=None):
    return CliRunner().invoke(main, ["--store", str(store.root), *args], input=input)


def test_cli_ls_show_and_resolution(store):
    res = _cli(store, "ls", "--metrics", "score", "--tag", "method=treat")
    assert res.exit_code == 0, res.output
    lines = res.output.splitlines()
    assert len(lines) == 4 and "score" in lines[0]
    assert all("treat" in line for line in lines[2:])
    # treat summary score: mean(0.5 + 0.02 i) + 0.3 = 0.91, plus seeded noise and the planted +0.2 / 12
    assert "0.927" in res.output and "0.926" in res.output
    assert _cli(store, "ls", "--tag", "seed=1").output.count("seed=1") == 2
    view = store.list(tags={"method": "treat", "seed": 0})[0]
    by_name = _cli(store, "show", "g/method=treat/seed=0")
    assert by_name.exit_code == 0 and f"id: {view.id}" in by_name.output and '"method": "treat"' in by_name.output
    by_prefix = _cli(store, "show", view.id[:-3])
    assert by_prefix.exit_code == 0 and f"id: {view.id}" in by_prefix.output
    amb = _cli(store, "show", "g")
    assert amb.exit_code == 2 and "ambiguous" in amb.output and view.id in amb.output
    assert "Traceback" not in amb.output
    unknown = _cli(store, "show", "zzz")
    assert unknown.exit_code == 2 and "no run matches" in unknown.output
    bad = _cli(store, "ls", "--tag", "oops")
    assert bad.exit_code == 2 and "key=value" in bad.output


def test_cli_diff_compare_and_report(store, tmp_path):
    res = _cli(store, "diff", "g/method=treat/seed=0", "g/method=base/seed=0", "--metrics", "score,len_words",
               "--movers", "score", "-k", "2")
    assert res.exit_code == 0, res.output
    row = next(line for line in res.output.splitlines() if line.startswith("score"))
    diff = float(row.split()[4])
    assert diff == pytest.approx(0.3 + 0.2 / N_ITEMS, abs=0.005)  # planted 0.3 plus the +0.2 item
    len_row = next(line for line in res.output.splitlines() if line.startswith("len_words"))
    assert float(len_row.split()[4]) == 0.0
    assert "improved on score:" in res.output and "regressed on score:" in res.output
    res = _cli(store, "compare", "--group", "g", "--by", "method", "--baseline", "base", "--metrics", "score")
    assert res.exit_code == 0, res.output
    line = next(ln for ln in res.output.splitlines() if ln.startswith("treat"))
    assert line.rstrip().endswith("up") and " 2 " in line and " 12 " in line
    out = tmp_path / "r.html"
    res = _cli(store, "report", "--group", "g", "--by", "method", "--baseline", "base", "--metrics", "score",
               "--curves", "loss", "--out", str(out))
    assert res.exit_code == 0 and out.exists() and "Forest plot" in out.read_text()
    res = _cli(store, "report", "--group", "g", "--by", "method", "--baseline", "nope", "--metrics", "score",
               "--out", str(out))
    assert res.exit_code == 2 and "baseline arm" in res.output and "Traceback" not in res.output


def test_cli_check_exit_codes(tmp_path):
    s = RunStore(tmp_path / "runs")
    _write_run(s, "base", 0)
    _write_run(s, "bad", 0, status="failed")
    ok = _cli(s, "check", "g/method=base/seed=0")
    assert ok.exit_code == 0 and "no flags" in ok.output
    bad = _cli(s, "check", "g/method=bad/seed=0", "--baseline", "g/method=base/seed=0")
    assert bad.exit_code == 1 and "run_not_completed" in bad.output and "alert" in bad.output


def test_cli_cache_and_missing_files(store, tmp_path):
    (store.root / "_cache" / "ns").mkdir(parents=True)
    (store.root / "_cache" / "ns" / "a.json").write_text("12345")
    res = _cli(store, "cache")
    assert res.exit_code == 0 and "ns" in res.output and "5" in res.output.splitlines()[-1]
    res = _cli(store, "label", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "l.jsonl"))
    assert res.exit_code == 2 and "Traceback" not in res.output
    res = _cli(store, "sweep", str(tmp_path / "missing.yaml"))
    assert res.exit_code == 2


def test_cli_label_and_label_score(store, tmp_path):
    pack, key = tmp_path / "pack.jsonl", tmp_path / "key.json"
    write_pack(pack, key, _pairs(3), seed=0)
    labels = tmp_path / "labels.jsonl"
    rows = [json.loads(line) for line in pack.read_text().splitlines()]
    keyd = json.loads(key.read_text())
    # choose the rloo side for every pair: 3 wins
    answers = "".join(("1" if keyd[r["pair_id"]]["1"] == "rloo" else "2") + "\n" for r in rows)
    res = _cli(store, "label", str(pack), "--out", str(labels), "--instruction", "Which is better?", input=answers)
    assert res.exit_code == 0, res.output
    assert "Which is better?" in res.output and "labelled 3 pair(s)" in res.output
    res = _cli(store, "label-score", str(labels), str(key), "--target", "rloo")
    assert res.exit_code == 0, res.output
    vals = res.output.splitlines()[-1].split()
    assert vals[:6] == ["rloo", "3", "3", "0", "0", "0.000"] and vals[6] == "1.000"
    assert float(vals[9]) == pytest.approx(0.25)  # 2 * 0.5^3


SWEEP_ENTRY = textwrap.dedent(
    """
    def entry(config, run):
        if config["x"] == 2:
            raise RuntimeError("boom")
        run.summary(y=config["x"])
    """
)


def test_cli_sweep_dry_run_and_failure(tmp_path, monkeypatch):
    (tmp_path / "cli_sweep_entry.py").write_text(SWEEP_ENTRY)
    monkeypatch.chdir(tmp_path)
    spec = tmp_path / "spec.yaml"
    spec.write_text("name: sw\nentrypoint: cli_sweep_entry:entry\ngrid:\n  x: [1, 2]\n")
    s = RunStore(tmp_path / "runs")
    res = _cli(s, "sweep", str(spec), "--dry-run")
    assert res.exit_code == 0, res.output
    assert "would run sw/x=1" in res.output and "would run sw/x=2" in res.output
    assert s.list() == []
    res = _cli(s, "sweep", str(spec))
    assert res.exit_code == 1, res.output
    assert "completed sw/x=1" in res.output and "failed sw/x=2" in res.output
    assert "done: 1 completed, 1 failed" in res.output
