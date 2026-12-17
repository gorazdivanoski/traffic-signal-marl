"""
Evaluation core: runs ONE episode for a given policy, density and seed.

Policies (the `policy` parameter):
    fixed      - default fixed timing from the net file (fixed_ts=True), no RL
    random     - random phase at every step
    cycle:K    - fixed cycle through the phases, switches every K decisions (K*5 s).
                              Runs in the same control mode as PPO/random (delta_time=5,
                              min_green=10), so the comparison is fair. cycle:6 = ~30 s of green.
    <name>     - name of a trained PPO model (<name>.zip)

Used by run_all_evals.py.
"""
import os
import numpy as np

from env_setup import setup_sumo
setup_sumo()

import sumo_rl
from marl_common import pad_observations, build_neighbors, COMM_DIM

project_path = os.path.dirname(os.path.abspath(__file__))

DENSITY_FILES = {
    "low": "grid_low.rou.xml",
    "medium": "grid.rou.xml",
    "high": "grid_high.rou.xml",
    "xhigh": "grid_xhigh.rou.xml",
}


def run_job(job):
    """job = (policy, density, seed) -> dictionary with metrics."""
    policy, density, seed = job
    route = DENSITY_FILES[density]

    raw_env = sumo_rl.parallel_env(
        net_file=os.path.join(project_path, "grid.net.xml"),
        route_file=os.path.join(project_path, route),
        use_gui=False,
        num_seconds=3600,
        delta_time=5,
        min_green=10,
        single_agent=False,
        fixed_ts=(policy == "fixed"),
    )
    possible = list(raw_env.possible_agents)
    max_obs_dim = max(raw_env.observation_space(a).shape[0] for a in possible)

    model = None
    cycle_k = None
    if policy.startswith("cycle:"):
        cycle_k = int(policy.split(":")[1])
    elif policy not in ("fixed", "random"):
        from stable_baselines3 import PPO
        model = PPO.load(os.path.join(project_path, policy + ".zip"))
    neighbors = None
    if model is not None and model.observation_space.shape[0] == max_obs_dim + len(possible) + COMM_DIM:
        neighbors = build_neighbors(os.path.join(project_path, "grid.net.xml"), possible)
    n_phases = {a: raw_env.action_space(a).n for a in possible}
    rng = np.random.default_rng(seed)

    obs_dict, _ = raw_env.reset(seed=seed)
    agents = list(raw_env.agents)

    waits, speeds, stopped = [], [], []
    t = 0
    done = False
    while not done:
        if policy == "fixed":
            acts = np.zeros(len(agents), dtype=int)  # ignored by fixed_ts
        elif policy == "random":
            acts = np.array([rng.integers(raw_env.action_space(a).n) for a in agents])
        elif cycle_k is not None:
            acts = np.array([(t // cycle_k) % raw_env.action_space(a).n for a in agents])
        else:
            acts, _ = model.predict(
                pad_observations(obs_dict, agents, max_obs_dim, neighbors, n_phases),
                deterministic=True
            )

        action_dict = {
            a: int(min(acts[i], raw_env.action_space(a).n - 1)) for i, a in enumerate(agents)
        }
        obs_dict, _, terms, truncs, infos = raw_env.step(action_dict)

        info = infos[agents[0]]
        waits.append(info.get("system_mean_waiting_time", 0.0))
        speeds.append(info.get("system_mean_speed", 0.0))
        stopped.append(info.get("system_total_stopped", 0.0))

        t += 1
        done = all(terms.get(a, False) or truncs.get(a, False) for a in agents)

    raw_env.close()
    return {
        "policy": policy,
        "density": density,
        "seed": seed,
        "wait": float(np.mean(waits)),
        "speed": float(np.mean(speeds)),
        "stopped": float(np.mean(stopped)),
        "max_wait": float(np.max(waits)),
    }
