"""On-policy MAPPO updates and optional TypeSafe teaching for fleet search."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import math
import os
import re

import httpx
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from uav_search.policy_runtime import Policy


@dataclass
class Decision:
    action_id: str
    observation: dict
    mask: np.ndarray
    action: int
    old_logp: float


@dataclass
class Transition:
    decisions: dict
    state: torch.Tensor
    value: float
    reward: float
    feedback: dict


class FleetMAPPO:
    def __init__(self, uav_ids, seed):
        torch.manual_seed(seed)
        self.uav_ids = tuple(uav_ids)
        # One separately updated actor per vehicle. Both start from the same APEX initialization.
        released = Policy()
        self.actors = {name: deepcopy(released.model.policy) for name in self.uav_ids}
        self.stats = released.stats
        self.optimizers = {name: torch.optim.Adam(actor.parameters(), lr=1e-4)
                           for name, actor in self.actors.items()}
        # Three real map channels pooled for each aircraft, plus pose and heading.
        self.critic = nn.Sequential(nn.Linear(len(self.uav_ids) * 53, 64), nn.Tanh(), nn.Linear(64, 1))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)

    def central_state(self, observations, frames, origin):
        from torch.nn.functional import adaptive_avg_pool3d

        parts = []
        for name in self.uav_ids:
            pooled = [adaptive_avg_pool3d(torch.as_tensor(np.ascontiguousarray(channel), dtype=torch.float32)[None],
                                          (1, 4, 4)).flatten() for channel in observations[name].values()]
            frame = frames[name]
            yaw = math.radians(frame.yaw_deg)
            pose = torch.tensor([*((frame.position - origin) / 200), math.sin(yaw), math.cos(yaw)],
                                dtype=torch.float32)
            parts.extend((*pooled, pose))
        return torch.cat(parts)

    def distribution(self, name, observations, masks):
        # The same frozen observation normalization and mask are used for sampling and PPO ratios.
        actor = self.actors[name]
        tensors, _ = actor.obs_to_tensor(self.stats.normalize_obs(observations))
        # The fleet controller holds cruise altitude. The two vertical actions are outside this action space.
        logits = actor.get_distribution(tensors).distribution.logits[..., :masks.shape[-1]]
        return Categorical(logits=logits.masked_fill(~torch.as_tensor(masks, dtype=torch.bool), -torch.inf))

    @torch.no_grad()
    def decide(self, name, action_id, observation, mask, *, greedy=False):
        if not mask.any():
            return None
        dist = self.distribution(name, observation, mask)
        action = dist.probs.argmax(-1) if greedy else dist.sample()
        return Decision(action_id, observation, mask, int(action.item()), float(dist.log_prob(action).item()))

    @torch.no_grad()
    def value(self, state):
        return float(self.critic(state).item())

    def update(self, episodes, scores, weight, *, minimum_scores=4):
        steps = [step for episode in episodes for step in episode.steps]
        advantages = []
        for episode in episodes:
            tail, next_value = 0., episode.bootstrap
            values = []
            for step in reversed(episode.steps):
                residual = step.reward + .99 * next_value - step.value
                tail = residual + .99 * .95 * tail
                values.append(tail)
                next_value = step.value
            advantages.extend(reversed(values))
        if not steps:
            raise ValueError('MAPPO received an empty rollout')
        base = torch.tensor(advantages, dtype=torch.float32)
        targets = base + torch.tensor([step.value for step in steps])
        states = torch.stack([step.state for step in steps])
        eligibility = {decision.action_id for step in steps for name, decision in step.decisions.items()
                       if decision is not None and step.feedback[name]['teacher_eligible']}
        scores = {key: value for key, value in scores.items()
                  if key in eligibility and math.isfinite(value) and 0 <= value <= 1}
        mean = float(np.mean(list(scores.values()))) if len(scores) >= minimum_scores else None
        critic_loss = 0.
        losses = {}
        for _ in range(4):
            critic_loss_t = (self.critic(states).squeeze(-1) - targets).square().mean()
            self.critic_optimizer.zero_grad()
            critic_loss_t.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), .5)
            self.critic_optimizer.step()
            critic_loss = float(critic_loss_t.detach())
            for name in self.uav_ids:
                selected = [(index, step.decisions[name]) for index, step in enumerate(steps)
                            if step.decisions[name] is not None and step.feedback[name]['actor_eligible']]
                if not selected:
                    continue
                indices, decisions = zip(*selected)
                adv = base[list(indices)]
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6) if len(adv) > 1 else adv
                if mean is not None:
                    adv = adv + weight * torch.tensor([scores.get(d.action_id, mean) - mean for d in decisions])
                observations = {key: np.stack([d.observation[key] for d in decisions])
                                for key in decisions[0].observation}
                distribution = self.distribution(name, observations, np.stack([d.mask for d in decisions]))
                ratios = torch.exp(distribution.log_prob(torch.tensor([d.action for d in decisions]))
                                   - torch.tensor([d.old_logp for d in decisions]))
                loss = -torch.minimum(ratios * adv, ratios.clamp(.8, 1.2) * adv).mean()
                loss -= .01 * distribution.entropy().mean()
                optimizer = self.optimizers[name]
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actors[name].parameters(), .5)
                optimizer.step()
                losses[name] = float(loss.detach())
        return dict(critic_loss=critic_loss, actor_losses=losses, scored=len(scores), eligible=len(eligibility),
                    score_mean=mean, teacher_applied=len(scores) if mean is not None and weight else 0)

    def save(self, path):
        torch.save(dict(actors={name: actor.state_dict() for name, actor in self.actors.items()},
                        critic=self.critic.state_dict()), path)


def hand_scores(episode):
    scores = {}
    for step in episode.steps:
        for name, decision in step.decisions.items():
            feedback = step.feedback[name]
            if decision is None or not feedback['teacher_eligible']:
                continue
            if feedback['peer_matches']:
                score = .95
            elif feedback['new_clues']:
                score = .72
            elif feedback['repeated_view'] or feedback['blocked']:
                score = .15
            else:
                score = min(.65, .4 + .005 * feedback['new_voxels'])
            scores[decision.action_id] = score
    return scores


class SystemOneTeacher:
    question = ('Did this executed action make concrete progress towards locating the stated target? '
                'Use only the observations recorded here. Credit a useful clue, a new independent view, '
                'or ruling out a plausible area. Credit cross-aircraft handoff only if the clue was '
                'in the recipient decision input and its follow-up was spatially consistent. '
                'Routine or duplicate scans provide less progress. Ignore the overall outcome as a shortcut.')

    def __init__(self, model, timeout=15.):
        self.model = model
        key = os.environ.get(self.key_variable, '').strip()
        if not key:
            raise RuntimeError(f'{self.key_variable} is required for {self.provider} scoring')
        self.client = httpx.Client(headers={'Authorization': f'Bearer {key}'}, timeout=timeout)

    def close(self):
        self.client.close()

    def score_action(self, state, action_id):
        request = dict(model=self.model, state=state, questions={
            action_id: dict(type='noul', instructions=f'Action {action_id}. {self.question}')})
        try:
            response = self.client.post(self.endpoint, json=request)
            if response.status_code in (401, 403):
                raise RuntimeError(f'{self.provider} authorization failed ({response.status_code})')
            response.raise_for_status()
            data = response.json()
            value = data['answers'][action_id]['noul']
            if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
                return action_id, None, 'invalid_score', None
            return action_id, float(value), 'ok', data.get('model')
        except httpx.TimeoutException:
            return action_id, None, 'timeout', None
        except httpx.HTTPStatusError as error:
            return action_id, None, f'http_{error.response.status_code}', None
        except (httpx.RequestError, ValueError, TypeError, KeyError):
            return action_id, None, 'request_or_parse_error', None

    def scores(self, episode, goal):
        state = dict(goal=goal, coordinate_system='scene_ned_m', timeline=episode.timeline)
        ids = [d.action_id for step in episode.steps for name, d in step.decisions.items()
               if d is not None and step.feedback[name]['teacher_eligible']]
        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(lambda action_id: self.score_action(state, action_id), ids))


class JevTeacher(SystemOneTeacher):
    provider = 'TypeSafe'
    key_variable = 'TYPESAFE_API_KEY'
    endpoint = 'https://api.typesafe.ai/v1/systemone'


class BailianDecisionTeacher(SystemOneTeacher):
    provider = 'Alibaba Cloud Bailian'
    key_variable = 'BAILIAN_DECISION_API_KEY'

    def __init__(self, timeout=15.):
        host = os.environ.get('BAILIAN_DECISION_API_HOST', '').strip()
        if not host:
            raise RuntimeError('BAILIAN_DECISION_API_HOST is required for Bailian decision scoring')
        match = re.fullmatch(
            r'(?:https://)?([a-z0-9-]+\.(?:cn-beijing|ap-southeast-1|us-east-1|eu-central-1|'
            r'ap-northeast-1|cn-hongkong)\.maas\.aliyuncs\.com)(?:/compatible-mode(?:/v1(?:/systemone)?)?)?/?',
            host, flags=re.IGNORECASE)
        if match is None:
            raise RuntimeError('BAILIAN_DECISION_API_HOST must be an official Bailian workspace host')
        self.endpoint = f'https://{match[1]}/compatible-mode/v1/systemone'
        super().__init__('decision-model', timeout)
