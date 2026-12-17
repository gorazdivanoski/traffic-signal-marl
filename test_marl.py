import os
import sys
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from env_setup import setup_sumo
setup_sumo()

import pettingzoo.utils.agent_selector

pettingzoo.utils.agent_selector = (
    pettingzoo.utils.agent_selector.agent_selector
)

import sumo_rl
from marl_common import SumoMARLVecEnv

# 3. Create the environment with the GUI enabled
raw_env = sumo_rl.parallel_env(
    net_file='grid.net.xml',
    route_file='grid.rou.xml',
    use_gui=True,  # Opens the SUMO GUI window
    num_seconds=1000,
    delta_time=5,
    min_green=10,
    single_agent=False
)

env = SumoMARLVecEnv(raw_env)

# 4. Load the trained model
print("\n Loading the trained model...")
model = PPO.load("marl_ppo_traffic")

# 5. Start the live testing
obs = env.reset()
print("\n Simulation started. Check the SUMO GUI window!")

for step in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, dones, info = env.step(action)

    if dones.any():
        obs = env.reset()

env.close()