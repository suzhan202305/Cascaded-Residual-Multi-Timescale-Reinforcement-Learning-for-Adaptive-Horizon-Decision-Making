# MIT License
#
# Copyright (c) 2023 Dibya Gjpsj
# Copyright (c) 2024 Robot Learning Lab (RLL) lab @ UC Berkeley
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from jaxrl_m.temporal import consistency_error, dual_gate, fuse
from jaxrl_m.horizon_attention import HorizonAttention
import functools
from jaxrl_m.typing import *


import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxrl_m.common import TrainState, target_update, nonpytree_field
from jaxrl_m.networks import Policy, ScaleCritic, ensemblize, WithEncoder
from jaxrl_m.vision import PixelEncoder, PixelTrunk

CRITIC_LOSS_REDUCTION = "sum_twins_then_mean_batch_scale"
VISUAL_ARCHITECTURE = "shared_critic_trunk50_private_actor_trunk"
CRITIC_FEATURE_LAYOUT = "private_last_hidden_per_scale_v1"

import flax
import flax.linen as nn

def _policy_observations(critic, observations):
    if observations.ndim >= 3:
        return jax.lax.stop_gradient(critic(observations, method='encode'))
    return observations


def _attention_observations(critic, observations):
    if observations.ndim >= 3:
        return jax.lax.stop_gradient(critic(observations, method='project'))
    return observations


class Temperature(nn.Module):
    initial_temperature: float = 1.0

    @nn.compact
    def __call__(self) -> jnp.ndarray:
        log_temp = self.param('log_temp',
                              init_fn=lambda key: jnp.full(
                                  (), jnp.log(self.initial_temperature)))
        return jnp.exp(log_temp)

class SACAgent(flax.struct.PyTreeNode):
    rng: PRNGKey
    critic: TrainState
    target_critic: TrainState
    actor: TrainState
    temp: TrainState
    attention: TrainState
    config: dict = nonpytree_field()

    @jax.jit
    def update(agent, batch: Batch):
        new_rng, curr_key, next_key = jax.random.split(agent.rng, 3)
        gammas = jnp.asarray(agent.config['gamma_list'])

        def reconstruct(residuals):
            parts = [residuals[..., 0]]
            for k in range(1, residuals.shape[-1]):
                parts.append(jax.lax.stop_gradient(parts[-1]) + residuals[..., k])
            return jnp.stack(parts, axis=-1)

        next_dist = agent.actor(_policy_observations(agent.critic, batch['next_observations']))
        next_actions, next_log_probs = next_dist.sample_and_log_prob(seed=next_key)
        next_residuals, _ = agent.target_critic(batch['next_observations'], next_actions)
        next_values = jnp.min(jnp.cumsum(next_residuals, axis=-1), axis=0)
        target = batch['rewards'][:, None] + batch['masks'][:, None] * gammas * next_values
        if agent.config['backup_entropy']:
            target -= batch['masks'][:, None] * gammas * next_log_probs[:, None] * agent.temp()
        target = jax.lax.stop_gradient(target)

        def critic_loss_fn(params):
            residuals, _ = agent.critic(batch['observations'], batch['actions'], params=params)
            values = reconstruct(residuals)
            zero = jnp.zeros_like(values[..., :1])
            anchors = jnp.concatenate((zero, jax.lax.stop_gradient(values[..., :-1])), axis=-1)
            regression = jnp.square(residuals - jax.lax.stop_gradient(target[None] - anchors)).sum(axis=0).mean()
            # H=1: the common immediate reward cancels between adjacent scales.
            projected = target[..., 1:] - target[..., :-1]
            errors = jnp.square(residuals[..., 1:] - projected[None])
            consistency = jnp.concatenate((jnp.zeros_like(values[..., :1]), errors), axis=-1).sum(axis=0).mean()
            loss = regression + agent.config['consistency_weight'] * consistency
            probe = jnp.concatenate((jnp.zeros_like(values[..., :1]), errors), axis=-1)
            return loss, dict(critic_loss=loss, critic_consistency_loss=consistency,
                probe_error=jax.lax.stop_gradient(probe))

        new_critic, critic_info = agent.critic.apply_loss_fn(loss_fn=critic_loss_fn, has_aux=True)
        # Probe comes from the real replay transitions. Semantic attention is
        # evaluated at the current policy actions and optimized with the actor.
        error = critic_info.pop('probe_error')

        def actor_loss_fn(actor_params, attention_params):
            policy_obs = _policy_observations(agent.critic, batch['observations'])
            dist = agent.actor(policy_obs, params=actor_params)
            actions, log_probs = dist.sample_and_log_prob(seed=curr_key)
            residuals, features = agent.critic(batch['observations'], actions)
            values = jnp.cumsum(residuals, axis=-1)
            # Preserve the original Q1-derived gate shared by both twins.
            attention = agent.attention(_attention_observations(agent.critic, batch['observations']),
                jax.lax.stop_gradient(features[0]),
                jax.lax.stop_gradient(values[0]), gammas, params=attention_params)
            alphas = dual_gate(error[0], attention)
            fused = [fuse(values[branch], alphas) for branch in range(2)]
            q_fused = jnp.minimum(fused[0], fused[1])
            loss = (log_probs * agent.temp() - q_fused).mean()
            return loss, dict(actor_loss=loss, entropy=-log_probs.mean(),
                q_fused=q_fused.mean(), active_horizon_index=alphas.sum(-1).mean(),
                lambda_probe_mean=(1.0/(1.0+error)).mean())

        (_, actor_info), gradients = jax.value_and_grad(actor_loss_fn,
            argnums=(0, 1), has_aux=True)(agent.actor.params, agent.attention.params)
        new_actor = agent.actor.apply_gradients(grads=gradients[0])
        new_attention = agent.attention.apply_gradients(grads=gradients[1])
        new_target_critic = target_update(agent.critic, agent.target_critic, agent.config['target_update_rate'])

        def temp_loss_fn(params):
            temperature = agent.temp(params=params)
            loss = (temperature * (actor_info['entropy'] - agent.config['target_entropy'])).mean()
            return loss, dict(temp_loss=loss, temperature=temperature)
        new_temp, temp_info = agent.temp.apply_loss_fn(loss_fn=temp_loss_fn, has_aux=True)
        return agent.replace(rng=new_rng, critic=new_critic, target_critic=new_target_critic,
            actor=new_actor, attention=new_attention, temp=new_temp), {
                **critic_info, **actor_info, **temp_info}

    @jax.jit
    def sample_actions(agent,
                       observations: np.ndarray,
                       *,
                       seed: PRNGKey,
                       temperature: float = 1.0,
                       ) -> jnp.ndarray:
        actions = agent.actor(_policy_observations(agent.critic, observations), temperature=temperature).sample(seed=seed)
        actions = jnp.clip(actions, -1, 1)
        return actions


def create_learner(
                 seed: int,
                 observations: jnp.ndarray,
                 actions: jnp.ndarray,
                 actor_lr: float = 3e-4,
                 critic_lr: float = 3e-4,
                 temp_lr: float = 3e-4,
                 hidden_dims: Sequence[int] = (256, 256),
                 gamma_list: tuple = (0.5, 0.9, 0.95, 0.99, 0.995),
                 tau: float = 0.005,
                 target_entropy: float = None,
                 backup_entropy: bool = True,
                 consistency_weight: float = 1.0,
                 feature_dim: int = 50,
            **kwargs):

        print('Extra kwargs:', kwargs)

        rng = jax.random.PRNGKey(seed)
        rng, actor_key, critic_key = jax.random.split(rng, 3)

        action_dim = actions.shape[-1]
        actor_def = Policy(hidden_dims, action_dim=action_dim, 
            log_std_min=-10.0, state_dependent_std=True, tanh_squash_distribution=True, final_fc_init_scale=1.0)


        num_scales = len(gamma_list)
        critic_def = ensemblize(ScaleCritic, num_qs=2)(hidden_dims=hidden_dims, num_scales=num_scales)
        if observations.ndim == 4:
            critic_def = WithEncoder(PixelEncoder(), critic_def, trunk=PixelTrunk(feature_dim))
            actor_def = WithEncoder(PixelTrunk(feature_dim), actor_def)
        critic_params = critic_def.init(critic_key, observations, actions)['params']
        critic = TrainState.create(critic_def, critic_params, tx=optax.adam(learning_rate=critic_lr))
        target_critic = TrainState.create(critic_def, critic_params)
        policy_obs = _policy_observations(critic, observations)
        actor_params = actor_def.init(actor_key, policy_obs)['params']
        actor = TrainState.create(actor_def, actor_params, tx=optax.adam(learning_rate=actor_lr))

        _, attention_key = jax.random.split(rng)
        attention_def = HorizonAttention(dim=hidden_dims[-1])
        residuals, features = critic(observations, actions)
        values = jnp.cumsum(residuals[0], axis=-1)
        attention_params = attention_def.init(attention_key, _attention_observations(critic, observations), features[0],
            values, jnp.asarray(gamma_list))['params']
        attention = TrainState.create(attention_def, attention_params,
            tx=optax.adam(learning_rate=actor_lr))

        temp_def = Temperature()
        temp_params = temp_def.init(rng)['params']
        temp = TrainState.create(temp_def, temp_params, tx=optax.adam(learning_rate=temp_lr))

        if target_entropy is None:
            target_entropy = -0.5 * action_dim

        # 替换 discount 为 gamma_list
        config = flax.core.FrozenDict(dict(
            gamma_list=gamma_list,
            target_update_rate=tau,
            target_entropy=target_entropy,
            backup_entropy=backup_entropy,
            consistency_weight=consistency_weight,            
        ))

        return SACAgent(rng, critic=critic, target_critic=target_critic, actor=actor, temp=temp, attention=attention, config=config)


def get_default_config():
    import ml_collections

    return ml_collections.ConfigDict({
        'actor_lr': 3e-4,
        'critic_lr': 3e-4,
        'temp_lr': 3e-4,
        'hidden_dims': (256, 256),
        'gamma_list': (0.5000, 0.8120, 0.9293, 0.9734, 0.9900), # 修改为配置的对数视界阶梯
        'tau': 0.005,
        'target_entropy': ml_collections.config_dict.placeholder(float),
        'backup_entropy': True,
    })