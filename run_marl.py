import os
import sys
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env import VecMonitor

from env_setup import setup_sumo
setup_sumo()

import pettingzoo.utils.agent_selector

pettingzoo.utils.agent_selector = (
    pettingzoo.utils.agent_selector.agent_selector
)

import sumo_rl
from marl_common import SumoMARLVecEnv


# 3. Create the environment using full paths to the project folder
project_path = os.path.dirname(os.path.abspath(__file__))

raw_env = sumo_rl.parallel_env(
    net_file=os.path.join(project_path, 'grid.net.xml'),
    route_file=os.path.join(project_path, 'grid.rou.xml'),
    use_gui=False,
    num_seconds=3600,
    delta_time=5,
    min_green=10,
    single_agent=False
)

env = SumoMARLVecEnv(raw_env)
env = VecMonitor(env)  # Enables rollout/ep_rew_mean generation and TensorBoard logging

# 4. PPO Model Initialization
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    ent_coef=0.01,
    tensorboard_log="./ppo_traffic_tensorboard/"
)

print("\n--- MARL PPO AGENT TRAINING STARTING ---")
model.learn(total_timesteps=500000)

model.save("marl_ppo_traffic")
print("\nModel successfully trained and saved as 'marl_ppo_traffic.zip'!")