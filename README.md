# Multi-Agent Reinforcement Learning for Traffic Signal Control

An academic project exploring traffic signal control using multi-agent reinforcement learning (MARL) in the SUMO traffic simulator. The project compares learned PPO policies with conventional traffic signal control strategies across different traffic densities.

## Features

- Simulated road network with 12 traffic-light agents.
- Shared Proximal Policy Optimization (PPO) policy with agent-specific observations and identifiers.
- Optional neighbor-aware observations (phase, average lane density and queue length for up to four neighboring intersections).
- Experimental reward-sharing variant for neighboring agents.
- Fixed-time, random and cyclic baselines; multiple PPO hyperparameter configurations and training seeds.
- Low, medium, high and extra-high traffic scenarios.
- CSV evaluation results and pretrained PPO model checkpoints.

## Technologies

Python, SUMO (Simulation of Urban MObility), SUMO-RL, PettingZoo, Gymnasium, Stable-Baselines3, PyTorch, NumPy and TensorBoard.

## Project structure

| File or pattern | Purpose |
| --- | --- |
| `marl_common.py` | Multi-agent environment adapter, observation padding, neighbor observations and optional reward sharing |
| `env_setup.py` | SUMO environment configuration |
| `grid.net.xml`, `grid*.rou.xml`, `trips.trips.xml` | Road network and traffic scenario files |
| `run_marl.py`, `train_experiments.py`, `train_seeds.py`, `train_comm.py` | PPO training and experiments |
| `eval_core.py`, `run_all_evals.py`, `evaluate.py` | Evaluation of control policies |
| `compare_models.py`, `compare_on_policy.py` | Model comparison utilities |
| `generate_traffic_variants.py`, `generate_heavy.py` | Traffic scenario generation |
| `test_env.py`, `test_marl.py` | Environment smoke check and graphical simulation demo |
| `ppo_*.zip`, `marl_ppo_traffic.zip` | Saved model checkpoints |
| `results_*.csv` | Recorded evaluation metrics |

Files are intentionally kept in the repository root because the original scripts locate scenarios and checkpoints there.

## Setup (Windows)

The included model metadata reports Python 3.14.2, Stable-Baselines3 2.9.0, PyTorch 2.13.0+cpu and Gymnasium 1.3.0. The requirements file is based on the versions in the supplied development environment; installation and simulation have not been independently retested.

1. Install Python and the SUMO desktop simulator: https://sumo.dlr.de/docs/Downloads.php
2. From the project directory, create a virtual environment and install dependencies:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

3. Edit `.env` so `SUMO_HOME` points to your actual SUMO installation directory. Do not commit `.env`.
4. Run the environment check:

```powershell
.venv\Scripts\python.exe test_env.py
```

## Run the simulation

Run the graphical demo using the supplied original PPO checkpoint:

```powershell
.venv\Scripts\python.exe test_marl.py
```

Evaluate fixed-time and random policies and a cyclic baseline:

```powershell
.venv\Scripts\python.exe run_all_evals.py --policies fixed random cycle:3 --densities low medium high xhigh --episodes 3 --workers 1 --out demo
```

Evaluate the saved neighbor-aware checkpoints:

```powershell
.venv\Scripts\python.exe run_all_evals.py --policies ppo_comm_obs_s0 ppo_comm_obs_s1 ppo_comm_obs_s2 --densities low medium high xhigh --episodes 3 --workers 1 --out comm_demo
```

Only load model checkpoints from sources you trust. The original demo and training scripts may require compatibility adjustments for particular SUMO/PettingZoo versions.

## Training

The traffic variants are already included. To regenerate them:

```powershell
.venv\Scripts\python.exe generate_traffic_variants.py
.venv\Scripts\python.exe generate_heavy.py
```

Example training commands (training can take substantial time and can overwrite matching checkpoints):

```powershell
.venv\Scripts\python.exe train_seeds.py --config lr3e4 --seed 1
.venv\Scripts\python.exe train_comm.py --variant obs --seed 0
```

## Recorded results

The supplied CSVs report mean waiting time, mean speed and mean stopped vehicles. For example, the extra-high traffic scenario in `results_xhigh_summary.csv` reports:

| Control policy | Mean waiting time (s) |
| --- | ---: |
| Fixed-time | 855.77 |
| Random | 791.32 |
| Cyclic (cycle:5) | 712.51 |
| PPO with neighbor observations | 724.69 |
| PPO without neighbor observations (lr3e4 configuration) | 731.42 |

Neighbor-aware PPO achieved lower mean waiting time than fixed-time and random control in this recorded scenario, but did not outperform the best tested cyclic baseline. Under low and medium traffic, the neighbor-aware and lr3e4 PPO configurations reported identical mean waiting times. These are simulation results, not evidence of real-world deployment or universal superiority. Results have not been independently reproduced.

## Academic context

Course project for Agent-Based Systems. This repository documents the implementation and experiments as an academic learning project.
