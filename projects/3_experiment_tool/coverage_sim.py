"""Does a 95% interval for "arm A minus arm B" cover 95% of the time when a few seeds share one test set?

    python projects/3_experiment_tool/coverage_sim.py

Simulates paired differences d[seed, item] = mean + seed effect + item effect + noise with a true mean of 0 and
counts how often each interval contains 0. Compared:

  crossed    runlab.stats.crossed_ci (variance components for seeds and items, Satterthwaite df)
  items      bootstrap over items of the seed-averaged differences (ignores that other seeds give other models)
  seeds      t-interval over the seed means (ignores that other test items give other means)
  pooled     t-interval over all seed-by-item cells as if independent

Writes coverage.json and prints a table.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats as st

from runlab.stats import crossed_ci

HERE = Path(__file__).resolve().parent
REGIMES = {  # (sd of the seed effect, sd of the item effect); cell noise has sd 1
    "seed variance dominates": (0.30, 0.10),
    "balanced": (0.10, 0.50),
    "item variance dominates": (0.02, 1.00),
    "noise only": (0.00, 0.00),
}
N_SEEDS, N_ITEMS, N_SIM, N_BOOT = 3, 300, 2000, 400


def simulate(sd_seed: float, sd_item: float, rng: np.random.Generator) -> dict[str, float]:
    hit = dict.fromkeys(("crossed", "items", "seeds", "pooled"), 0)
    for _ in range(N_SIM):
        d = rng.normal(0, sd_seed, (N_SEEDS, 1)) + rng.normal(0, sd_item, (1, N_ITEMS)) + rng.normal(0, 1.0, (N_SEEDS, N_ITEMS))
        out = crossed_ci(d)
        hit["crossed"] += out["lo"] <= 0 <= out["hi"]
        per_item = d.mean(axis=0)
        boot = per_item[rng.integers(0, N_ITEMS, (N_BOOT, N_ITEMS))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        hit["items"] += lo <= 0 <= hi
        seed_means = d.mean(axis=1)
        half = st.t.ppf(0.975, N_SEEDS - 1) * seed_means.std(ddof=1) / np.sqrt(N_SEEDS)
        hit["seeds"] += abs(seed_means.mean()) <= half
        half = st.t.ppf(0.975, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size)
        hit["pooled"] += abs(d.mean()) <= half
    return {k: v / N_SIM for k, v in hit.items()}


def main() -> None:
    rng = np.random.default_rng(0)
    results = {name: simulate(*sds, rng) for name, sds in REGIMES.items()}
    payload = {"n_seeds": N_SEEDS, "n_items": N_ITEMS, "n_sim": N_SIM, "n_boot": N_BOOT, "regimes": {k: list(v) for k, v in REGIMES.items()},
               "coverage": results, "mc_se_at_95": float(np.sqrt(0.95 * 0.05 / N_SIM))}
    (HERE / "coverage.json").write_text(json.dumps(payload, indent=1))
    print(f"coverage of a nominal 95% interval, {N_SEEDS} seeds x {N_ITEMS} items, {N_SIM} simulations per row")
    print(f"{'regime':26s} {'sd seed':>8s} {'sd item':>8s} {'crossed':>8s} {'items':>8s} {'seeds':>8s} {'pooled':>8s}")
    for name, cov in results.items():
        s, i = REGIMES[name]
        print(f"{name:26s} {s:8.2f} {i:8.2f} {cov['crossed']:8.3f} {cov['items']:8.3f} {cov['seeds']:8.3f} {cov['pooled']:8.3f}")


if __name__ == "__main__":
    main()
