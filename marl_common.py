import xml.etree.ElementTree as ET
import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv

# ---- Communication between traffic lights (neighboring intersections) ----
# Each agent gets a short summary of up to 4 neighbors (west, east, south, north):
# [phase0, phase1, mean density, mean queue] -> 4 x 4 = 16 numbers.
MAX_NEIGHBORS = 4
NEIGHBOR_FEATS = 4
COMM_DIM = MAX_NEIGHBORS * NEIGHBOR_FEATS


def build_neighbors(net_file, tl_ids):
    """Neighbors by direction (W, E, S, N) for each traffic light, from the coordinates in the net file.
        Only intersections with a traffic light count as neighbors; the others give zeros."""
    root = ET.parse(net_file).getroot()
    pos = {j.get("id"): (float(j.get("x")), float(j.get("y")))
           for j in root.iter("junction") if not j.get("id").startswith(":")}
    tl = set(tl_ids)
    neighbors = {a: [None] * MAX_NEIGHBORS for a in tl_ids}
    for e in root.iter("edge"):
        if e.get("function") == "internal":
            continue
        f, t = e.get("from"), e.get("to")
        if f not in tl or t not in tl:
            continue
        dx = pos[t][0] - pos[f][0]
        dy = pos[t][1] - pos[f][1]
        if abs(dx) >= abs(dy):
            slot = 0 if dx < 0 else 1
        else:
            slot = 2 if dy < 0 else 3
        neighbors[f][slot] = t
    return neighbors


def neighbor_summary(obs, n_phases):
    """obs = [phase(n_phases), min_green, density per lane..., queue per lane...]"""
    ng = n_phases
    phase = np.zeros(2, dtype=np.float32)
    phase[:min(2, ng)] = obs[:min(2, ng)]
    rest = obs[ng + 1:]
    n = len(rest) // 2
    dens = float(np.mean(rest[:n])) if n else 0.0
    queue = float(np.mean(rest[n:2 * n])) if n else 0.0
    return np.array([phase[0], phase[1], dens, queue], dtype=np.float32)


def comm_vector(obs_dict, agent, neighbors, n_phases):
    parts = []
    for nb in neighbors[agent]:
        if nb is None or nb not in obs_dict:
            parts.append(np.zeros(NEIGHBOR_FEATS, dtype=np.float32))
        else:
            parts.append(neighbor_summary(obs_dict[nb], n_phases[nb]))
    return np.concatenate(parts)


def pad_observations(obs_dict, agents, max_obs_dim, neighbors=None, n_phases=None):
    """Without neighbors = same as before (old models). With neighbors, comm_vector is added."""
    num_agents = len(agents)
    padded = []
    for i, agent in enumerate(agents):
        obs = obs_dict[agent]
        pad_width = max_obs_dim - obs.shape[0]
        obs_padded = np.pad(obs, (0, pad_width), 'constant')

        agent_id = np.zeros(num_agents, dtype=np.float32)
        agent_id[i] = 1.0

        vec = [obs_padded, agent_id]
        if neighbors is not None:
            vec.append(comm_vector(obs_dict, agent, neighbors, n_phases))
        padded.append(np.concatenate(vec))
    return np.array(padded, dtype=np.float32)


class SumoMARLVecEnv(VecEnv):

    def __init__(self, env, neighbors=None, reward_alpha=0.0):
        self.env = env
        self.neighbors = neighbors
        self.reward_alpha = reward_alpha
        self.n_phases = {a: env.action_space(a).n for a in env.possible_agents}
        self.agents = env.possible_agents
        self.num_agents = len(self.agents)

        self.max_obs_dim = max(env.observation_space(a).shape[0] for a in self.agents)
        self.max_act_dim = max(env.action_space(a).n for a in self.agents)

        total_obs_dim = self.max_obs_dim + self.num_agents + (COMM_DIM if neighbors else 0)

        obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(total_obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Discrete(self.max_act_dim)

        super().__init__(self.num_agents, obs_space, act_space)

    def _pad_obs(self, obs_dict):
        return pad_observations(obs_dict, self.agents, self.max_obs_dim,
                                self.neighbors, self.n_phases)

    def reset(self):
        obs_dict, _ = self.env.reset()
        return self._pad_obs(obs_dict)

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        action_dict = {}
        for i, agent in enumerate(self.agents):

            valid_actions = self.env.action_space(agent).n
            action_dict[agent] = int(min(self.actions[i], valid_actions - 1))

        next_obs, rewards, terms, truncs, _ = self.env.step(action_dict)

        obs_array = self._pad_obs(next_obs)
        if self.neighbors is not None and self.reward_alpha > 0:
            # shared reward: (1-a)*own + a*mean of the neighbors' rewards
            mixed = {}
            for agent in self.agents:
                nb = [rewards[n] for n in self.neighbors[agent] if n is not None and n in rewards]
                own = rewards[agent]
                mixed[agent] = own if not nb else (1 - self.reward_alpha) * own + self.reward_alpha * float(np.mean(nb))
            rewards = mixed
        rewards_array = np.array([rewards[agent] for agent in self.agents], dtype=np.float32)
        dones_array = np.array([terms[agent] or truncs[agent] for agent in self.agents], dtype=bool)

        if dones_array.any():
            obs_array = self.reset()

        infos = [{} for _ in range(self.num_envs)]
        return obs_array, rewards_array, dones_array, infos

    def close(self):
        self.env.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.env, attr_name) for _ in self.agents]

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, **method_kwargs):
        pass

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
