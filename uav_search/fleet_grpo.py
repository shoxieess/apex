"""Shared actor and group-relative updates for synchronized fleet search."""
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.functional import adaptive_avg_pool3d, adaptive_max_pool3d

from uav_search.fleet_mappo import Decision


LOCAL_CHANNELS = ('attraction_map_input', 'exploration_map_input', 'obstacle_map_input')


def pool(channels):
    maps = [torch.as_tensor(x, dtype=torch.float32)[None] for x in channels]
    return torch.cat([op(x, (2, 5, 5)).flatten() for op, x in zip(
        (adaptive_max_pool3d, adaptive_avg_pool3d, adaptive_avg_pool3d), maps)])


class FleetGRPO(nn.Module):
    def __init__(self, task, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.regions = {a.uav_id: np.array(a.region_xy) for a in task.aircraft}
        self.global_encoder = nn.Sequential(nn.Linear(150, 32), nn.Tanh())
        self.local_encoder = nn.Sequential(nn.Linear(150 + 9, 64), nn.Tanh())
        self.head = nn.Sequential(nn.Linear(160, 64), nn.Tanh(), nn.Linear(64, 4))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=.001)

    def forward(self, state):
        global_map = self.global_encoder(state[:, :150])
        local = self.local_encoder(state[:, 150:])
        peers = (local.sum(0, keepdim=True) - local) / max(len(local) - 1, 1)
        return self.head(torch.cat((global_map, local, peers), dim=-1))

    @torch.no_grad()
    def joint(self, snapshot, observations, frames, origin, masks, episode_id, tick, greedy):
        shared = pool([snapshot.attraction[..., 0].transpose(2, 0, 1),
                       snapshot.explored.transpose(2, 0, 1), snapshot.occupied.transpose(2, 0, 1)])
        rows = []
        for name, frame in frames.items():
            yaw = math.radians(frame.yaw_deg)
            bounds = (self.regions[name] - np.tile(frame.position[:2], 2)) / 20
            pose = torch.tensor([*((frame.position - origin) / 200), math.sin(yaw), math.cos(yaw),
                                 *bounds], dtype=torch.float32)
            rows.append(torch.cat((shared, pool([observations[name][key] for key in LOCAL_CHANNELS]), pose)))
        state = torch.stack(rows)
        if 'peer_direction' in observations[next(iter(frames))]:
            state = torch.cat((state, torch.stack([observations[n]['peer_direction'] for n in frames])), dim=1)
        logits = self(state)
        decisions = {}
        for i, name in enumerate(frames):
            mask = masks[name]
            decisions[name] = None
            if mask.any():
                dist = Categorical(logits=logits[i].masked_fill(~torch.as_tensor(mask), -torch.inf))
                action = dist.probs.argmax() if greedy else dist.sample()
                decisions[name] = Decision(f'{episode_id}:{name}:{tick}', {}, mask, action.item(),
                                           dist.log_prob(action).item())
        return state, decisions

    def update(self, episodes, scores, weight, budget, *, credit=None):
        rewards, team = team_advantages([e.result for e in episodes], budget)
        rows = [(step, index, d, advantage, step.feedback[name]['teacher_eligible'])
                for episode, advantage in zip(episodes, team) for step in episode.steps
                for index, (name, d) in enumerate(step.decisions.items())
                if d is not None and step.feedback[name]['actor_eligible']]
        if not rows:
            raise ValueError('No sampled actions in group')
        valid = {d.action_id: scores[d.action_id] for _, _, d, _, eligible in rows
                 if eligible and d.action_id in scores and 0 <= scores[d.action_id] <= 1}
        applied = valid if len(valid) >= 4 else {}
        center = float(np.mean(list(applied.values()))) if applied else 0.
        advantages = torch.tensor([a + weight * (applied.get(d.action_id, center) - center)
                                   for _, _, d, a, _ in rows], dtype=torch.float32)
        if credit is not None:
            advantages = torch.tensor([a + credit.terms.get(d.action_id,0.) for _,_,d,a,_ in rows],
                                      dtype=torch.float32)
        masks = torch.as_tensor(np.stack([d.mask for _, _, d, _, _ in rows]))
        actions = torch.tensor([d.action for _, _, d, _, _ in rows])
        old = torch.tensor([d.old_logp for _, _, d, _, _ in rows])
        steps = [step for episode in episodes for step in episode.steps]
        for epoch in range(3):
            predictions = {id(step): self(step.state) for step in steps}
            logits = torch.stack([predictions[id(step)][index] for step, index, *_ in rows])
            dist = Categorical(logits=logits.masked_fill(~masks, -torch.inf))
            ratio = (dist.log_prob(actions) - old).exp()
            if epoch == 0:
                replay_error = (ratio - 1).abs().max().item()
                if replay_error > 1e-5:
                    raise ValueError('Rollout probabilities do not match frozen policy')
            loss = -torch.minimum(ratio * advantages, ratio.clamp(.8, 1.2) * advantages).mean()
            if credit is not None and credit.links:
                loss = loss + credit.loss(self, predictions)
            self.optimizer.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.parameters(), 1., error_if_nonfinite=True)
            # A group without any advantage must not advance Adam's previous momentum.
            if advantages.any() or (credit is not None and credit.links):
                self.optimizer.step()
        return dict(rewards=rewards.tolist(), reward_variance=float(rewards.var()), team=team.tolist(),
                    actions=len(rows), scored=len(valid), coverage=len(valid)/len(rows), teacher_applied=len(applied),
                    score_mean=center, replay_error=replay_error, grad_norm=norm.item(), loss=loss.item(),
                    entropy=dist.entropy().mean().item(), clipped=((ratio-1).abs() > .2).float().mean().item())


def team_advantages(results, budget):
    rewards = np.array([-1. if r.get('safety_violation') else
                        float(r['correct_localization']) - .2 * min(r['capped_seconds']/budget, 1.)
                        for r in results])
    std = rewards.std()
    return rewards, (rewards - rewards.mean()) / std if std > 1e-8 else np.zeros_like(rewards)
