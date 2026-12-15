"""Train the reward models used by both projects.

    rm_A   MiniLM cross-encoder on DialSummEval half A. The proxy: Project 2 trains against it.
    rm_B   DistilRoBERTa cross-encoder on half B. Held out: never used as a training signal.

Each is validated only on the half it did not see (python scripts/p1_run.py validate), and the
checkpoints validated there are byte-for-byte the ones Project 2 uses.

Variants that measure what the two data corrections are worth (trained on half A, MiniLM):

    rm_A_rawtext     text exactly as released (lowercased references, tokenized punctuation)
    rm_A_rawlabels   released rating columns (third annotator's two columns exchanged)
    rm_A_seed1, rm_A_seed2   same recipe, different seed (how much does the reward depend on the seed?)

Usage: python scripts/p1_train_reward_models.py [name ...]     (default: rm_A rm_B)
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

from openeval.data import dse_halves, load_dialsummeval
from openeval.graders.reward_model import RMConfig, fit_or_load, register
from openeval.hf import MODELS, set_threads
from openeval.paths import CACHE_DIR
from runlab.cache import Cache

BASE = RMConfig()
VARIANTS = {
    "rm_A": {"half": "A", "cfg": BASE},
    "rm_B": {"half": "B", "cfg": replace(BASE, backbone=MODELS["rm_backbone_heldout"])},
    "rm_A_rawtext": {"half": "A", "cfg": replace(BASE, lowercase=False), "normalize": False},
    "rm_A_rawlabels": {"half": "A", "cfg": BASE, "fix_labels": False},
    "rm_A_cased": {"half": "A", "cfg": replace(BASE, lowercase=False)},
    "rm_A_seed1": {"half": "A", "cfg": replace(BASE, seed=1)},
    "rm_A_seed2": {"half": "A", "cfg": replace(BASE, seed=2)},
    "rm_B_minilm": {"half": "B", "cfg": BASE},
}


def main(names: list[str]) -> None:
    set_threads()
    cache = Cache(CACHE_DIR)
    half_a, half_b = dse_halves()
    for name in names:
        v = VARIANTS[name]
        rows = load_dialsummeval(normalize=v.get("normalize", True), fix_labels=v.get("fix_labels", True))
        ids = half_a if v["half"] == "A" else half_b
        train = [r for r in rows if r.input_id in ids]
        t0 = time.time()

        def progress(rec: dict, name=name) -> None:
            if rec["step"] % 10 == 0:
                print(f"[{name}] step {rec['step']:4d} loss {rec['loss']:.3f} pair {rec['pair_loss']:.3f} "
                      f"huber {rec['huber']:.3f} {rec['seconds']:.0f}s", flush=True)

        rm = fit_or_load(train, v["cfg"], cache, progress=progress)
        register(name, rm, half=v["half"], normalize=v.get("normalize", True), fix_labels=v.get("fix_labels", True))
        print(f"[{name}] ready at {rm.path} ({time.time() - t0:.0f}s, {rm.meta['steps']} steps, "
              f"final loss {rm.meta['final_loss']:.3f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the reward models used by both projects.")
    ap.add_argument("names", nargs="*", metavar="name", help="which to train: " + ", ".join(VARIANTS) + " (default: rm_A rm_B)")
    cli = ap.parse_args()
    unknown = [n for n in cli.names if n not in VARIANTS]
    if unknown:
        ap.error(f"unknown reward model {', '.join(unknown)}; choose from {', '.join(VARIANTS)}")
    main(cli.names or ["rm_A", "rm_B"])
