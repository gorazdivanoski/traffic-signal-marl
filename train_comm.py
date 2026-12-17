"""
Training with COMMUNICATION between neighboring traffic lights.

Variants:
    obs     - each agent's observation includes a summary of its 4 neighbors
                        (phase, density, queue)
    obsrew  - same + shared reward: 0.5*own + 0.5*mean of the neighbors

Base configuration = ppo_lr3e4_ent001 (for direct comparison with the models without communication).

Examples:
  python train_comm.py --variant obs    --seed 0
  python train_comm.py --variant obsrew --seed 0
Saved as ppo_comm_obs_s0.zip / ppo_comm_obsrew_s0.zip.
"""
import os
import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

from env_setup import setup_sumo
setup_sumo()

import sumo_rl
from marl_common import SumoMARLVecEnv, build_neighbors

project_path = os.path.dirname(os.path.abspath(__file__))
VARIANTS = {"obs": 0.0, "obsrew": 0.5}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=list(VARIANTS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=300_000)
    args = parser.parse_args()

    run_name = f"ppo_comm_{args.variant}_s{args.seed}"
    print(f"Training {run_name} ({args.steps} steps)")

    net = os.path.join(project_path, "grid.net.xml")
    raw_env = sumo_rl.parallel_env(
        net_file=net,
        route_file=os.path.join(project_path, "grid.rou.xml"),
        use_gui=False, num_seconds=3600, delta_time=5, min_green=10,
        single_agent=False,
    )
    neighbors = build_neighbors(net, list(raw_env.possible_agents))
    env = VecMonitor(SumoMARLVecEnv(raw_env, neighbors=neighbors,
                                    reward_alpha=VARIANTS[args.variant]))

    model = PPO("MlpPolicy", env, verbose=1, seed=args.seed,
                learning_rate=3e-4, ent_coef=0.01, n_steps=2048, batch_size=64, gamma=0.99,
                tensorboard_log="./ppo_traffic_tensorboard/")
    model.learn(total_timesteps=args.steps, tb_log_name=run_name)
    model.save(os.path.join(project_path, run_name))
    env.close()
    print(f"Saved: {run_name}.zip")


if __name__ == "__main__":
    main()
