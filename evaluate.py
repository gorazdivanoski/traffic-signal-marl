"""
Unified script for evaluating traffic-signal control.

Supports 3 modes, all measured with the SAME real traffic metrics
(not the RL reward), for a direct, objective comparison:

    fixed   - default fixed signal timing (no RL) -> BASELINE
    random  - random phase choice at every step (lower bound)
    trained - trained PPO model (marl_common.SumoMARLVecEnv adapter)

Metrics:
    - system_mean_waiting_time: mean waiting time per vehicle (s)
    - system_mean_speed:        mean speed of all vehicles (m/s)
    - system_total_stopped:     number of vehicles with speed < 0.1 m/s at that moment

Usage examples (in a terminal, with .venv activated):
  python evaluate.py --mode fixed   --episodes 3 --out results_fixed.csv
  python evaluate.py --mode trained --model marl_ppo_traffic --episodes 3 --out results_trained.csv
  python evaluate.py --mode random  --episodes 3 --out results_random.csv

To compare different traffic configurations:
  python evaluate.py --mode fixed   --route grid_high.rou.xml --episodes 3
  python evaluate.py --mode trained --route grid_high.rou.xml --model marl_ppo_traffic --episodes 3
"""
import os
import argparse
import csv
import numpy as np

from env_setup import setup_sumo
setup_sumo()

import sumo_rl
from marl_common import pad_observations

project_path = os.path.dirname(os.path.abspath(__file__))


def run_episode(raw_env, mode, model=None, max_obs_dim=None, seed=None):
    obs_dict, _ = raw_env.reset(seed=seed)
    agents = list(raw_env.agents)

    step_waiting_times = []
    step_speeds = []
    step_stopped = []

    done = False
    while not done:
        if mode == 'fixed':
            # fixed_ts ignores the values, but PettingZoo still requires
            # an entry for every agent in the dictionary
            action_dict = {a: 0 for a in agents}
        elif mode == 'random':
            action_dict = {a: raw_env.action_space(a).sample() for a in agents}
        elif mode == 'trained':
            padded_obs = pad_observations(obs_dict, agents, max_obs_dim)
            actions, _ = model.predict(padded_obs, deterministic=True)
            action_dict = {}
            for i, a in enumerate(agents):
                valid = raw_env.action_space(a).n
                action_dict[a] = int(min(actions[i], valid - 1))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        obs_dict, rewards, terms, truncs, infos = raw_env.step(action_dict)

        if agents:
            # the system_* keys are duplicated in every agent, we take them from the first
            info = infos[agents[0]]
            step_waiting_times.append(info.get('system_mean_waiting_time', 0.0))
            step_speeds.append(info.get('system_mean_speed', 0.0))
            step_stopped.append(info.get('system_total_stopped', 0.0))

        done = (len(agents) == 0) or all(
            terms.get(a, False) or truncs.get(a, False) for a in agents
        )

    return {
        'mean_waiting_time': float(np.mean(step_waiting_times)) if step_waiting_times else 0.0,
        'mean_speed': float(np.mean(step_speeds)) if step_speeds else 0.0,
        'mean_stopped': float(np.mean(step_stopped)) if step_stopped else 0.0,
        'max_waiting_time': float(np.max(step_waiting_times)) if step_waiting_times else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluation of baseline / random / trained PPO model.")
    parser.add_argument('--mode', choices=['fixed', 'random', 'trained'], required=True)
    parser.add_argument('--model', default='marl_ppo_traffic', help="Name of the .zip model (without extension) for --mode trained")
    parser.add_argument('--route', default='grid.rou.xml')
    parser.add_argument('--net', default='grid.net.xml')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--num-seconds', type=int, default=3600)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--out', default=None, help="CSV file where per-episode results will be saved")
    args = parser.parse_args()

    model = None
    max_obs_dim = None
    if args.mode == 'trained':
        from stable_baselines3 import PPO
        model = PPO.load(args.model)

    results = []
    for ep in range(args.episodes):
        raw_env = sumo_rl.parallel_env(
            net_file=os.path.join(project_path, args.net),
            route_file=os.path.join(project_path, args.route),
            use_gui=args.gui,
            num_seconds=args.num_seconds,
            delta_time=5,
            min_green=10,
            single_agent=False,
            fixed_ts=(args.mode == 'fixed'),
        )

        if args.mode == 'trained' and max_obs_dim is None:
            agents = raw_env.possible_agents
            max_obs_dim = max(raw_env.observation_space(a).shape[0] for a in agents)

        metrics = run_episode(raw_env, args.mode, model=model, max_obs_dim=max_obs_dim, seed=ep)
        raw_env.close()
        metrics['episode'] = ep
        results.append(metrics)
        print(f"[{args.mode}] Episode {ep + 1}/{args.episodes}: "
              f"average waiting time={metrics['mean_waiting_time']:.2f}s, "
              f"average speed={metrics['mean_speed']:.2f}m/s, "
              f"average stopped vehicles={metrics['mean_stopped']:.1f}")

    avg_waiting = float(np.mean([r['mean_waiting_time'] for r in results]))
    avg_speed = float(np.mean([r['mean_speed'] for r in results]))
    avg_stopped = float(np.mean([r['mean_stopped'] for r in results]))

    print(f"\n=== SUMMARY ({args.mode}, {args.episodes} episodes, route={args.route}) ===")
    print(f"average waiting time: {avg_waiting:.2f} sec")
    print(f"average speed:          {avg_speed:.2f} m/s")
    print(f"average stopped vehicles:  {avg_stopped:.1f}")

    if args.out:
        out_path = os.path.join(project_path, args.out)
        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f, fieldnames=['episode', 'mean_waiting_time', 'mean_speed', 'mean_stopped', 'max_waiting_time']
            )
            writer.writeheader()
            writer.writerows(results)
        print(f"Results saved to: {out_path}")

if __name__ == '__main__':
    main()
