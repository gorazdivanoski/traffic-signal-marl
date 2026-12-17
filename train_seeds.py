"""
Trains one PPO configuration with a given seed (for several seeds per configuration).

Examples:
  python train_seeds.py --config lr3e4 --seed 1
  python train_seeds.py --config lr3e4 --seed 2
  python train_seeds.py --config lr1e3 --seed 1
  python train_seeds.py --config lr1e3 --seed 2

The model is saved as <name>_s<seed>.zip (e.g. ppo_lr3e4_ent001_s1.zip), and
the TensorBoard log under the same name. The original models without a suffix are seed 0.
"""
import os
import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

from env_setup import setup_sumo
setup_sumo()

import sumo_rl
from marl_common import SumoMARLVecEnv

project_path = os.path.dirname(os.path.abspath(__file__))

CONFIGS = {
    "lr3e4": dict(name="ppo_lr3e4_ent001", learning_rate=3e-4, ent_coef=0.01,
                  n_steps=2048, batch_size=64, gamma=0.99),
    "lr1e4": dict(name="ppo_lr1e4_ent0", learning_rate=1e-4, ent_coef=0.0,
                  n_steps=2048, batch_size=64, gamma=0.99),
    "lr1e3": dict(name="ppo_lr1e3_ent005", learning_rate=1e-3, ent_coef=0.05,
                  n_steps=1024, batch_size=128, gamma=0.95),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=list(CONFIGS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=300_000)
    args = parser.parse_args()

    cfg = CONFIGS[args.config]
    run_name = f"{cfg['name']}_s{args.seed}"
    print(f"Training {run_name} ({args.steps} steps, seed={args.seed})")

    raw_env = sumo_rl.parallel_env(
        net_file=os.path.join(project_path, "grid.net.xml"),
        route_file=os.path.join(project_path, "grid.rou.xml"),
        use_gui=False,
        num_seconds=3600,
        delta_time=5,
        min_green=10,
        single_agent=False,
    )
    env = VecMonitor(SumoMARLVecEnv(raw_env))

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=args.seed,
        learning_rate=cfg["learning_rate"],
        n_steps=cfg["n_steps"],
        batch_size=cfg["batch_size"],
        gamma=cfg["gamma"],
        ent_coef=cfg["ent_coef"],
        tensorboard_log="./ppo_traffic_tensorboard/",
    )
    model.learn(total_timesteps=args.steps, tb_log_name=run_name)
    model.save(os.path.join(project_path, run_name))
    env.close()
    print(f"Saved: {run_name}.zip")


if __name__ == "__main__":
    main()
