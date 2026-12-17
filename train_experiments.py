"""
Trains several PPO configurations sequentially (hyperparameter comparison),
each with its own TensorBoard log name and its own saved .zip, for direct
comparison in TensorBoard and via evaluate.py.

When finished, open TensorBoard:
  tensorboard --logdir=./ppo_traffic_tensorboard/
and compare the rollout/ep_rew_mean curves for each name in EXPERIMENTS.

To also compare them on real traffic metrics (not just the RL reward):
  python evaluate.py --mode trained --model ppo_lr3e4_ent001 --episodes 3
  python evaluate.py --mode trained --model ppo_lr1e4_ent0   --episodes 3
  python evaluate.py --mode trained --model ppo_lr1e3_ent005 --episodes 3
"""
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

from env_setup import setup_sumo
setup_sumo()

import sumo_rl
from marl_common import SumoMARLVecEnv

project_path = os.path.dirname(os.path.abspath(__file__))

# ---- Define the configurations to compare ----
# Feel free to add/remove combinations here.
EXPERIMENTS = [
    {
        "name": "ppo_lr3e4_ent001",     # the current, already validated configuration
        "learning_rate": 3e-4,
        "ent_coef": 0.01,
        "n_steps": 2048,
        "batch_size": 64,
        "gamma": 0.99,
    },
    {
        "name": "ppo_lr1e4_ent0",       # the original configuration (no exploration bonus)
        "learning_rate": 1e-4,
        "ent_coef": 0.0,
        "n_steps": 2048,
        "batch_size": 64,
        "gamma": 0.99,
    },
    {
        "name": "ppo_lr1e3_ent005",     # more aggressive learning + more exploration
        "learning_rate": 1e-3,
        "ent_coef": 0.05,
        "n_steps": 1024,
        "batch_size": 128,
        "gamma": 0.95,
    },
]

TOTAL_TIMESTEPS = 300_000   # adjust to the available time (each experiment runs separately!)
ROUTE_FILE = "grid.rou.xml"
NET_FILE = "grid.net.xml"


def make_env():
    raw_env = sumo_rl.parallel_env(
        net_file=os.path.join(project_path, NET_FILE),
        route_file=os.path.join(project_path, ROUTE_FILE),
        use_gui=False,
        num_seconds=3600,
        delta_time=5,
        min_green=10,
        single_agent=False,
    )
    env = SumoMARLVecEnv(raw_env)
    env = VecMonitor(env)
    return env


def main():
    for cfg in EXPERIMENTS:
        print(f"\n{'=' * 60}")
        print(f"Starting experiment: {cfg['name']}")
        print(f"{'=' * 60}")

        env = make_env()

        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            learning_rate=cfg["learning_rate"],
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            gamma=cfg["gamma"],
            ent_coef=cfg["ent_coef"],
            tensorboard_log="./ppo_traffic_tensorboard/",
        )

        model.learn(total_timesteps=TOTAL_TIMESTEPS, tb_log_name=cfg["name"])
        model.save(cfg["name"])
        env.close()

        print(f"Experiment '{cfg['name']}' has been saved as '{cfg['name']}.zip'")

    print("\nAll experiments completed.")
    # print("Open TensorBoard to compare the training curves:")
    # print("  tensorboard --logdir=./ppo_traffic_tensorboard/")


if __name__ == "__main__":
    main()
