"""
Check: do different policies really lead to the same simulation?

For each policy runs 1 episode (seed=0) and records the actions of all agents
at every step. Prints:
    - hash of the whole action sequence (same hash = exactly the same behaviour),
    - mean waiting time,
    - % of identical actions relative to the first policy.

It additionally includes "always0" (always action 0) and "random" as controls:
if these give a waiting time similar to the trained models, the improvement does not
come from learning, but from the control mode in sumo_rl.

Usage:
  python compare_on_policy.py
  python compare_on_policy.py marl_ppo_traffic ppo_lr3e4_ent001 always0 random
"""
import os
import sys
import hashlib
import numpy as np

from env_setup import setup_sumo
setup_sumo()

import sumo_rl
from stable_baselines3 import PPO
from marl_common import pad_observations, build_neighbors, COMM_DIM

project_path = os.path.dirname(os.path.abspath(__file__))

DEFAULT = [
    "marl_ppo_traffic",
    "ppo_lr3e4_ent001",
    "ppo_lr1e4_ent0",
    "ppo_lr1e3_ent005",
    "always0",
    "random",
]
names = sys.argv[1:] or DEFAULT


def run(name, seed=0):
    raw_env = sumo_rl.parallel_env(
        net_file=os.path.join(project_path, "grid.net.xml"),
        route_file=os.path.join(project_path, "grid.rou.xml"),
        use_gui=False,
        num_seconds=3600,
        delta_time=5,
        min_green=10,
        single_agent=False,
    )
    possible = list(raw_env.possible_agents)
    max_obs_dim = max(raw_env.observation_space(a).shape[0] for a in possible)

    model = None
    if name not in ("always0", "random") and not name.startswith("cycle:"):
        model = PPO.load(os.path.join(project_path, name + ".zip"))
    neighbors = None
    if model is not None and model.observation_space.shape[0] == max_obs_dim + len(possible) + COMM_DIM:
        neighbors = build_neighbors(os.path.join(project_path, "grid.net.xml"), possible)
    n_phases = {a: raw_env.action_space(a).n for a in possible}
    rng = np.random.default_rng(0)

    obs_dict, _ = raw_env.reset(seed=seed)
    agents = list(raw_env.agents)

    seq, waits = [], []
    done = False
    t = 0
    while not done:
        if name == "always0":
            acts = np.zeros(len(agents), dtype=int)
        elif name == "random":
            acts = np.array([rng.integers(raw_env.action_space(a).n) for a in agents])
        elif name.startswith("cycle:"):
            k = int(name.split(":")[1])
            acts = np.array([(t // k) % raw_env.action_space(a).n for a in agents])
        else:
            acts, _ = model.predict(pad_observations(obs_dict, agents, max_obs_dim, neighbors, n_phases), deterministic=True)

        action_dict = {
            a: int(min(acts[i], raw_env.action_space(a).n - 1)) for i, a in enumerate(agents)
        }
        seq.append([action_dict[a] for a in agents])

        obs_dict, _, terms, truncs, infos = raw_env.step(action_dict)
        waits.append(infos[agents[0]].get("system_mean_waiting_time", 0.0))
        done = all(terms.get(a, False) or truncs.get(a, False) for a in agents)
        t += 1

    raw_env.close()
    return np.array(seq, dtype=np.int8), float(np.mean(waits))


def main():
    results = {}
    for name in names:
        print(f"\n--- {name} ---")
        try:
            results[name] = run(name)
        except Exception as e:
            print(f"Error for {name}: {e}")

    ref_name = next(iter(results))
    ref_seq = results[ref_name][0]

    print("\n=== RESULTS ===")
    print(f"{'policy':22s} {'action hash':14s} {'wait(s)':>10s} {'same actions as ' + ref_name:>34s}")
    for name, (seq, wait) in results.items():
        h = hashlib.md5(seq.tobytes()).hexdigest()[:12]
        if seq.shape == ref_seq.shape:
            same = f"{float(np.mean(seq == ref_seq)) * 100:.2f}%"
        else:
            same = "different length"
        print(f"{name:22s} {h:14s} {wait:10.4f} {same:>34s}")


if __name__ == "__main__":
    main()
