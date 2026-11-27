"""Load and evaluate the released APEX PPO and its observation statistics."""

import math

import numpy as np


class MockVecEnv:
    def __init__(self, observation_space, action_space):
        self.observation_space = observation_space
        self.action_space = action_space
        self.num_envs = 1
        self.render_mode = None

    def step(self, actions):
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError

    def close(self):
        pass


def policy_inputs(memory, snapshot, frame, *, task_attraction=None):
    from uav_search.action_model_inputs_test import map_input_preparation

    orientation = int(math.floor((45 - frame.yaw_deg) / 90)) % 4
    centre = memory.grid(frame.position)
    attraction = snapshot.attraction
    if task_attraction is not None:
        attraction = np.zeros_like(task_attraction)
        # Project out-of-window target evidence onto the visible edge of the PPO crop.
        # Keep the original RGB-D point in the task evidence, independent of this cue.
        extent = np.array([9, 9, 4])
        low = np.maximum(centre - extent, 0)
        high = np.minimum(centre + extent, np.asarray(attraction.shape[:3]) - 1)
        for cell in np.argwhere(task_attraction[..., 0] > 0):
            visible = tuple(np.clip(cell, low, high))
            attraction[visible + (0,)] = max(attraction[visible + (0,)], task_attraction[tuple(cell) + (0,)])
    return map_input_preparation(attraction, snapshot.explored.astype(np.float32),
                                 snapshot.occupied.astype(np.float32),
                                 {'position': centre, 'orientation': orientation})


class Policy:
    def __init__(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize
        from uav_search.config import ACTION_MODEL_PATH, STATS_PATH

        self.model = PPO.load(ACTION_MODEL_PATH, device='cpu')
        env = MockVecEnv(self.model.observation_space, self.model.action_space)
        self.stats = VecNormalize.load(STATS_PATH, env)
        self.stats.training = False

    def probabilities(self, inputs):
        import torch

        tensor, _ = self.model.policy.obs_to_tensor(self.stats.normalize_obs(inputs))
        with torch.inference_mode():
            return self.model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()[0]
