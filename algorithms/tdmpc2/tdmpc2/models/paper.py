from copy import deepcopy

import numpy as np
import torch
from horizon_attention import ScaleGateReadout
import torch.nn as nn
import torch.nn.functional as F

from tdmpc2.common import layers, math, init

class SharedCriticTrunk(nn.Sequential):
    """Native NormedLinear blocks with the shared training dropout mask."""

    def forward(self, x, dropout_mask=None):
        for layer in self:
            weight, bias = layer.weight, layer.bias
            norm_weight, norm_bias = layer.ln.weight, layer.ln.bias
            x = F.linear(x, weight, bias)
            if layer.dropout is not None:
                x = layer.dropout(x) if dropout_mask is None else x * dropout_mask
            x = F.layer_norm(x, layer.ln.normalized_shape, norm_weight, norm_bias, layer.ln.eps)
            x = layer.act(x)
        return x


class CascadedCritic(nn.Module):
    """Share the first critic block and give each scale its own final hidden block."""

    def __init__(self, cfg):
        super().__init__()
        self.num_scales = cfg.num_scales
        self.num_bins = max(cfg.num_bins, 1)
        self.hidden_dim = cfg.mlp_dim
        input_dim = cfg.latent_dim + cfg.action_dim + cfg.task_dim
        native = layers.mlp(input_dim, 2 * [cfg.mlp_dim], self.num_bins,
                            dropout=cfg.dropout)
        self.features = SharedCriticTrunk(native[0])
        self.scale_features = nn.ModuleList([native[1]] + [
            layers.NormedLinear(self.hidden_dim, self.hidden_dim)
            for _ in range(1, self.num_scales)
        ])
        self.heads = nn.ModuleList([
            nn.Linear(self.hidden_dim, self.num_bins) for _ in range(self.num_scales)
        ])

    def _dropout_mask(self, x, training):
        dropout = self.features[0].dropout
        if dropout is None:
            return None
        return F.dropout(x.new_ones((*x.shape[:-1], self.hidden_dim)),
                         p=dropout.p, training=training)

    def forward(self, x, return_features=False, isolate_critic=False, critic_training=None,
                *, features_only=False, dropout_mask=None):
        training = self.training if critic_training is None else critic_training
        # The native first-layer dropout mask is shared by all scales.
        if dropout_mask is None:
            dropout_mask = self._dropout_mask(x, training)
        shared = self.features(x, dropout_mask=dropout_mask)
        features = [branch(shared) for branch in self.scale_features]
        if features_only:
            return torch.stack(features, dim=-2)
        outputs = torch.cat([head(h) for head, h in zip(self.heads, features)], dim=-1)
        if return_features:
            return torch.stack(features, dim=-2), outputs
        return outputs

    def extract_features(self, x):
        return self.forward(x, features_only=True)

    def forward_with_features(self, x):
        features, outputs = self.forward(x, return_features=True)
        return features, outputs.reshape(*outputs.shape[:-1], self.num_scales, self.num_bins)

class WorldModel(nn.Module):
    """
    TD-MPC2 implicit world model architecture.
    Can be used for both single-task and multi-task experiments.
    """

    critic_layout = "private_last_hidden_per_scale_v1"

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_scales = cfg.num_scales

        if cfg.multitask:
            self._task_emb = nn.Embedding(len(cfg.tasks), cfg.task_dim, max_norm=1)
            self._action_masks = torch.zeros(len(cfg.tasks), cfg.action_dim)
            for i in range(len(cfg.tasks)):
                self._action_masks[i, : cfg.action_dims[i]] = 1.0

        self._encoder = layers.enc(cfg)

        self._dynamics = layers.mlp(
            cfg.latent_dim + cfg.action_dim + cfg.task_dim,
            2 * [cfg.mlp_dim],
            cfg.latent_dim,
            act=layers.SimNorm(cfg),
        )

        self._reward = layers.mlp(
            cfg.latent_dim + cfg.action_dim + cfg.task_dim,
            2 * [cfg.mlp_dim],
            max(cfg.num_bins, 1),
        )

        self._pi = layers.mlp(
            cfg.latent_dim + cfg.task_dim,
            2 * [cfg.mlp_dim],
            2 * cfg.action_dim
        )


        # ===============================
        # Dual-track attention modules
        # ===============================

        self._state_query_proj = nn.Linear(
            cfg.latent_dim + (cfg.task_dim if cfg.multitask else 0),
            cfg.mlp_dim
        )

        self._attn_key_proj = nn.Linear(
            cfg.mlp_dim + 2,
            cfg.mlp_dim
        )

        self._horizon_attention = nn.MultiheadAttention(
            embed_dim=cfg.mlp_dim,
            num_heads=cfg.get("attention_heads", cfg.num_heads),
            batch_first=True,
        )


        self._attn_lambda = ScaleGateReadout(cfg.mlp_dim)


        critics = [
            CascadedCritic(cfg)
            for _ in range(cfg.num_q)
        ]

        self._critic_modules = tuple(critics)
        self._critic_param_names = [name for name, _ in critics[0].named_parameters()]

        self._Qs = layers.Ensemble(
            critics
        )


        self.apply(init.weight_init)

        init.zero_([self._reward[-1].weight])
        init.zero_([
            param for name, param in zip(self._critic_param_names, self._Qs.params)
            if name.startswith("heads.") and name.endswith(".weight")
        ])

        self._target_Qs = deepcopy(self._Qs).requires_grad_(False)


        self.log_std_min = torch.tensor(cfg.log_std_min)
        self.log_std_dif = torch.tensor(cfg.log_std_max) - self.log_std_min

    def extract_Q_features(self, z, a, task, q_idx):
        if self.cfg.multitask:
            z = self.task_emb(z, task)
        x = torch.cat((z, a), dim=-1)
        parameters = {name: value[q_idx] for name, value in
            zip(self._critic_param_names, self._Qs.params)}
        return torch.func.functional_call(
            self._critic_modules[q_idx], parameters, (x,), {"features_only": True}
        )

    def attention_parameters(self):
        for module in [self._state_query_proj, self._attn_key_proj,
                       self._horizon_attention, self._attn_lambda]:
            yield from module.parameters()


    def get_attn_lambda(self, z, a, task, discounts, values, q_idx):
        state = self.task_emb(z, task) if self.cfg.multitask else z
        query = self._state_query_proj(state.detach()).unsqueeze(1)
        h = self.extract_Q_features(z, a, task, q_idx).detach()
        # Shapes are explicit: features [B,S,D], values [S,B]. No B==S heuristic.
        v = values.detach().transpose(0, 1).unsqueeze(-1)
        gamma = discounts.view(1, -1, 1).expand(h.shape[0], -1, 1)
        tokens = self._attn_key_proj(torch.cat((h, v, gamma), dim=-1))
        context, _ = self._horizon_attention(query, tokens, tokens, need_weights=False)
        return self._attn_lambda(context.squeeze(1), tokens)

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to(self, *args, **kwargs):
        """
        Overriding `to` method to also move additional tensors to device.
        """
        super().to(*args, **kwargs)
        if self.cfg.multitask:
            self._action_masks = self._action_masks.to(*args, **kwargs)
        self.log_std_min = self.log_std_min.to(*args, **kwargs)
        self.log_std_dif = self.log_std_dif.to(*args, **kwargs)
        return self

    def train(self, mode=True):
        """
        Overriding `train` method to keep target Q-networks in eval mode.
        """
        super().train(mode)
        for template in self._critic_modules:
            template.train(mode)
        self._target_Qs.train(False)
        return self

    def track_q_grad(self, mode=True):
        """
        Enables/disables gradient tracking of Q-networks.
        Avoids unnecessary computation during policy optimization.
        This method also enables/disables gradients for task embeddings.
        """
        for p in self._Qs.parameters():
            p.requires_grad_(mode)
            
        if self.cfg.multitask:
            for p in self._task_emb.parameters():
                p.requires_grad_(mode)
                
    def soft_update_target_Q(self):
        """
        Soft-update target Q-networks using Polyak averaging.
        """
        with torch.no_grad():
            for p, p_target in zip(self._Qs.parameters(), self._target_Qs.parameters()):
                p_target.data.lerp_(p.data, self.cfg.tau)

    def task_emb(self, x, task):
        """
        Continuous task embedding for multi-task experiments.
        Retrieves the task embedding for a given task ID `task`
        and concatenates it to the input `x`.
        """
        if isinstance(task, int):
            task = torch.tensor([task], device=x.device)
        emb = self._task_emb(task.long())
        if x.ndim == 3:
            emb = emb.unsqueeze(0).repeat(x.shape[0], 1, 1)
        elif emb.shape[0] == 1:
            emb = emb.repeat(x.shape[0], 1)
        return torch.cat([x, emb], dim=-1)

    def encode(self, obs, task):
        """
        Encodes an observation into its latent representation.
        This implementation assumes a single state-based observation.
        """
        if self.cfg.multitask:
            obs = self.task_emb(obs, task)
        if self.cfg.obs == "rgb" and obs.ndim == 5:
            return torch.stack([self._encoder[self.cfg.obs](o) for o in obs])
        return self._encoder[self.cfg.obs](obs)

    def next(self, z, a, task):
        """
        Predicts the next latent state given the current latent state and action.
        """
        if self.cfg.multitask:
            z = self.task_emb(z, task)
        z = torch.cat([z, a], dim=-1)
        return self._dynamics(z)

    def reward(self, z, a, task):
        """
        Predicts instantaneous (single-step) reward.
        """
        if self.cfg.multitask:
            z = self.task_emb(z, task)
        z = torch.cat([z, a], dim=-1)
        return self._reward(z)

    def pi(self, z, task):
        """
        Samples an action from the policy prior.
        The policy prior is a Gaussian distribution with
        mean and (log) std predicted by a neural network.
        """
        if self.cfg.multitask:
            z = self.task_emb(z, task)

        # Gaussian policy prior
        mu, log_std = self._pi(z).chunk(2, dim=-1)
        log_std = math.log_std(log_std, self.log_std_min, self.log_std_dif)
        eps = torch.randn_like(mu)

        if self.cfg.multitask:  # Mask out unused action dimensions
            mu = mu * self._action_masks[task]
            log_std = log_std * self._action_masks[task]
            eps = eps * self._action_masks[task]
            action_dims = self._action_masks.sum(-1)[task].unsqueeze(-1)
        else:  # No masking
            action_dims = None

        log_pi = math.gaussian_logprob(eps, log_std, size=action_dims)
        pi = mu + eps * log_std.exp()
        mu, pi, log_pi = math.squash(mu, pi, log_pi)

        return mu, pi, log_pi, log_std

    def _q_dropout_masks(self, x):
        critic = self._critic_modules[0]
        if critic.features[0].dropout is None:
            return None
        # Draw in native ensemble order, even when only two members are used.
        return torch.vmap(lambda _: critic._dropout_mask(x, True), randomness="different")(
            torch.arange(self.cfg.num_q, device=x.device)
        )

    def consume_Q_dropout(self, z, a, task):
        if self.training:
            if self.cfg.multitask:
                z = self.task_emb(z, task)
            self._q_dropout_masks(torch.cat((z, a), dim=-1))

    def Q(self, z, a, task, return_type="min", target=False, isolate_critic=False, *, members=None):
        """Predict residual logits or a reconstructed full state-action value.

        all returns logits with shape [num_q, *batch, num_scales, num_bins].
        Pass members with all to return only those ensemble members, in order.
        min and avg reconstruct the longest-scale value by summing decoded
        residuals, then reduce two randomly sampled ensemble members.
        Their output shape is [*batch, 1], following the native Q interface.
        """
        assert return_type in {"min", "avg", "all"}

        if self.cfg.multitask:
            z = self.task_emb(z, task)
        z = torch.cat([z, a], dim=-1)
        ensemble = self._target_Qs if target else self._Qs
        critic_training = self.training and not target
        if members is not None:
            if return_type != "all":
                raise ValueError('members requires return_type="all"')
            indices = torch.as_tensor(members, dtype=torch.long).to(z.device, non_blocking=True)

        if members is None:
            out = ensemble(z, isolate_critic=isolate_critic, critic_training=critic_training)
        else:
            params = [param.index_select(0, indices) for param in ensemble.params]
            masks = self._q_dropout_masks(z) if critic_training else None
            if masks is None:
                out = ensemble.vmap(params, (), z, isolate_critic=isolate_critic, critic_training=False)
            else:
                critic = self._critic_modules[0]

                def evaluate(member_params, dropout_mask):
                    named_params = dict(zip(self._critic_param_names, member_params))
                    return torch.func.functional_call(
                        critic, named_params, (z,),
                        {"isolate_critic": isolate_critic, "dropout_mask": dropout_mask},
                    )

                out = torch.vmap(evaluate)(params, masks.index_select(0, indices))

        num_q = out.shape[0]
        batch_shape = out.shape[1:-1]
        num_bins = max(self.cfg.num_bins, 1)
        out = out.view(num_q, *batch_shape, self.num_scales, num_bins)
        if return_type == "all":
            return out

        Q1_logits, Q2_logits = out[
            np.random.choice(self.cfg.num_q, 2, replace=False)]
        # Decoding preserves the final scalar axis. Reduce only the scale axis.
        Q1 = math.two_hot_inv(Q1_logits, self.cfg).sum(dim=-2)
        Q2 = math.two_hot_inv(Q2_logits, self.cfg).sum(dim=-2)
        return torch.minimum(Q1, Q2) if return_type == "min" else (Q1 + Q2) / 2
