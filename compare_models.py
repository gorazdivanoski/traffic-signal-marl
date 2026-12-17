"""
Diagnostics: are the saved PPO models really different?

Runs 3 checks:
    1. Hash and size of each .zip (are the files identical).
    2. Difference in the network weights (are the parameters different).
    3. Which actions each model picks on the SAME observations (are the policies the same,
          and does some model always pick the same action).

Usage:
  python compare_models.py
  python compare_models.py marl_ppo_traffic ppo_lr3e4_ent001 ppo_lr1e4_ent0 ppo_lr1e3_ent005
"""
import os
import sys
import hashlib
import numpy as np

from env_setup import setup_sumo
setup_sumo()

import sumo_rl
from stable_baselines3 import PPO
from marl_common import pad_observations

project_path = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MODELS = [
    "marl_ppo_traffic",
    "ppo_lr3e4_ent001",
    "ppo_lr1e4_ent0",
    "ppo_lr1e3_ent005",
]
models_names = sys.argv[1:] or DEFAULT_MODELS


def file_info(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:12], os.path.getsize(path)


def collect_observations(num_steps=60):
    raw_env = sumo_rl.parallel_env(
        net_file=os.path.join(project_path, "grid.net.xml"),
        route_file=os.path.join(project_path, "grid.rou.xml"),
        use_gui=False,
        num_seconds=3600,
        delta_time=5,
        min_green=10,
        single_agent=False,
    )
    agents = list(raw_env.possible_agents)
    max_obs_dim = max(raw_env.observation_space(a).shape[0] for a in agents)

    obs_dict, _ = raw_env.reset()
    all_obs = [pad_observations(obs_dict, agents, max_obs_dim)]
    for _ in range(num_steps):
        actions = {a: raw_env.action_space(a).sample() for a in agents}
        obs_dict, _, terms, truncs, _ = raw_env.step(actions)
        all_obs.append(pad_observations(obs_dict, agents, max_obs_dim))
        if all(terms.get(a, False) or truncs.get(a, False) for a in agents):
            break
    raw_env.close()
    return np.concatenate(all_obs, axis=0)


def main():
    print("=== 1. Files ===")
    loaded = {}
    for name in models_names:
        path = os.path.join(project_path, name + ".zip")
        if not os.path.exists(path):
            print(f"{name:22s} DOES NOT EXIST ({path})")
            continue
        digest, size = file_info(path)
        mtime = os.path.getmtime(path)
        print(f"{name:22s} hash={digest}  size={size}  mtime={mtime:.0f}")
        loaded[name] = PPO.load(path)

    if len(loaded) < 2:
        print("At least 2 models are needed for comparison.")
        return

    ref_name = list(loaded.keys())[0]
    ref_params = loaded[ref_name].get_parameters()["policy"]

    print(f"\n=== 2. Weight difference (relative to {ref_name}) ===")
    for name, model in loaded.items():
        params = model.get_parameters()["policy"]
        max_diff = max(
            float((params[k] - ref_params[k]).abs().max()) for k in ref_params
        )
        print(f"{name:22s} max |difference| = {max_diff:.6f}")

    print("\n=== 3. Actions on the same observations ===")
    obs = collect_observations()
    print(f"Collected observations: {obs.shape[0]}")
    ref_actions, _ = loaded[ref_name].predict(obs, deterministic=True)
    for name, model in loaded.items():
        actions, _ = model.predict(obs, deterministic=True)
        same = float(np.mean(actions == ref_actions)) * 100
        counts = np.bincount(actions, minlength=int(max(ref_actions.max(), actions.max())) + 1)
        print(f"{name:22s} same actions as {ref_name}: {same:5.1f}%   action distribution: {counts.tolist()}")


if __name__ == "__main__":
    main()
