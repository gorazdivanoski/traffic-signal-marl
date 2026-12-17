"""
Evaluates several policies on several densities in parallel and prints/saves
a summary table (mean and standard deviation).

Policies:
    fixed, random, cycle:K (fixed cycle), and all PPO models (.zip).
    Models are found automatically: every marl_ppo*.zip / ppo_*.zip in the folder.
    Models with the suffix _s1, _s2 ... are grouped as seeds of the same configuration.

Examples:
    # 1) baselines only (no models)
  python run_all_evals.py --policies fixed random cycle:3 cycle:6 cycle:9 cycle:12 --out baselines

    # 2) models only (found automatically)
  python run_all_evals.py --policies models --out models

    # 3) everything at once
  python run_all_evals.py --out all

Output: results_<out>_raw.csv (per episode) and results_<out>_summary.csv.
"""
import os
import re
import csv
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from eval_core import run_job, DENSITY_FILES, project_path

BASELINES = ["fixed", "random", "cycle:3", "cycle:6", "cycle:9", "cycle:12"]


def discover_models():
    names = []
    for f in sorted(os.listdir(project_path)):
        if f.endswith(".zip") and f.startswith(("marl_ppo", "ppo_")):
            names.append(os.path.splitext(f)[0])
    return names


def group_name(policy):
    return re.sub(r"_s\d+$", "", policy)


def summarize(raw):
    groups = {}
    for r in raw:
        groups.setdefault((group_name(r["policy"]), r["density"]), []).append(r)

    rows = []
    for (group, density), items in groups.items():
        row = {"policy": group, "density": density, "episodes": len(items)}
        per_policy = {}
        for r in items:
            per_policy.setdefault(r["policy"], []).append(r)
        row["n_models"] = len(per_policy)
        for key in ("wait", "speed", "stopped"):
            vals = np.array([r[key] for r in items])
            row[key + "_mean"] = float(vals.mean())
            row[key + "_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        seed_means = [np.mean([r["wait"] for r in v]) for v in per_policy.values()]
        row["wait_between_seeds_std"] = (
            float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else float("nan")
        )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=None,
                        help="fixed random cycle:K <model> ... or 'models' for all models")
    parser.add_argument("--densities", nargs="+", default=["low", "medium", "high"],
                        choices=list(DENSITY_FILES))
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", default="all")
    args = parser.parse_args()

    if args.policies is None:
        policies = BASELINES + discover_models()
    else:
        policies = []
        for p in args.policies:
            policies.extend(discover_models() if p == "models" else [p])

    jobs = [(p, d, s) for p in policies for d in args.densities for s in range(args.episodes)]
    print(f"Policies ({len(policies)}): {policies}")
    print(f"Total episodes: {len(jobs)}, parallel processes: {args.workers}\n")

    raw = []
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run_job, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                r = fut.result()
            except Exception as e:
                failed.append(job)
                print(f"[{i}/{len(jobs)}] ERROR {job}: {e}")
                continue
            raw.append(r)
            print(f"[{i}/{len(jobs)}] {r['policy']:22s} {r['density']:7s} seed={r['seed']} "
                  f"wait={r['wait']:.3f}s speed={r['speed']:.2f} stopped={r['stopped']:.1f}")

    raw_path = os.path.join(project_path, f"results_{args.out}_raw.csv")
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "density", "seed", "wait", "speed", "stopped", "max_wait"])
        w.writeheader()
        w.writerows(sorted(raw, key=lambda r: (r["density"], r["policy"], r["seed"])))

    rows = summarize(raw)
    fields = ["policy", "density", "episodes", "n_models",
              "wait_mean", "wait_std", "wait_between_seeds_std",
              "speed_mean", "speed_std", "stopped_mean", "stopped_std"]
    summary_path = os.path.join(project_path, f"results_{args.out}_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["density"], r["wait_mean"])))

    print("\n=== SUMMARY TABLE (sorted by waiting time within each density) ===")
    for density in args.densities:
        print(f"\n--- {density} ---")
        print(f"{'policy':24s}{'n':>3s}{'wait(s)':>11s}{'±':>8s}{'seed std':>11s}{'speed':>9s}{'stopped':>9s}")
        for r in sorted([x for x in rows if x["density"] == density], key=lambda x: x["wait_mean"]):
            print(f"{r['policy']:24s}{r['n_models']:3d}{r['wait_mean']:11.3f}{r['wait_std']:8.3f}"
                  f"{r['wait_between_seeds_std']:11.3f}{r['speed_mean']:9.2f}{r['stopped_mean']:9.1f}")

    cycles = [r for r in rows if r["policy"].startswith("cycle:")]
    if cycles:
        print("\nBest fixed cycle per density:")
        for density in args.densities:
            c = [r for r in cycles if r["density"] == density]
            if c:
                b = min(c, key=lambda x: x["wait_mean"])
                print(f"  {density}: {b['policy']} (wait {b['wait_mean']:.3f}s)")

    if failed:
        print(f"\nFailed jobs ({len(failed)}): {failed}")
    print(f"\nSaved: {raw_path}\n          {summary_path}")


if __name__ == "__main__":
    main()
