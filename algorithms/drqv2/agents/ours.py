"""Historical reduced DrQ-v2 structure with manuscript consistency and dual gating."""
import torch
from torch import nn
from torch.nn import functional as F

import utils
from horizon_attention import ScaleGateReadout
from agents.components import Actor, CascadeAgent, Encoder, RandomShiftsAug


class ResidualHead(nn.Module):
    """One temporal scale's hidden representation and residual prediction."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, state_action):
        features = self.hidden(state_action)
        return self.output(features), features


class Critic(nn.Module):
    """Twin residual critics sharing a visual trunk across temporal scales."""

    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim, num_scales=5):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(repr_dim, feature_dim), nn.LayerNorm(feature_dim), nn.Tanh()
        )
        input_dim = feature_dim + action_shape[0]
        self.Q1_heads = nn.ModuleList(
            ResidualHead(input_dim, hidden_dim) for _ in range(num_scales)
        )
        self.Q2_heads = nn.ModuleList(
            ResidualHead(input_dim, hidden_dim) for _ in range(num_scales)
        )
        self.apply(utils.weight_init)

    def forward(self, obs, action, return_features=False):
        state_action = torch.cat((self.trunk(obs), action), dim=-1)
        q1, features1 = zip(*(head(state_action) for head in self.Q1_heads))
        q2 = [head(state_action)[0] for head in self.Q2_heads]
        q1_residuals = torch.cat(q1, dim=1)
        q2_residuals = torch.cat(q2, dim=1)
        if return_features:
            return q1_residuals, q2_residuals, torch.stack(features1, dim=1)
        return q1_residuals, q2_residuals


class CrossAttention(nn.Module):
    def __init__(self, query_dim, key_dim, hidden_dim, num_heads=1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(query_dim, hidden_dim)
        self.k_proj = nn.Linear(key_dim, hidden_dim)
        self.v_proj = nn.Linear(key_dim, hidden_dim)
        
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, query, tokens):
        batch, scales, _ = tokens.shape
        q = self.q_proj(query).reshape(batch, 1, self.num_heads, self.head_dim)
        keys = self.k_proj(tokens)
        k = keys.reshape(batch, scales, self.num_heads, self.head_dim)
        v = self.v_proj(tokens).reshape(batch, scales, self.num_heads, self.head_dim)
        context = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        context = self.out_proj(context.reshape(batch, -1))
        return context, keys


class QWeightPredictor(nn.Module):
    def __init__(self, critic_num, hidden_dim_predictor, repr_dim, key_dim, device, gamma_list):
        super().__init__()
        self.critic_num = critic_num
        self.device = device
        self.gammas_tensor = torch.tensor(gamma_list, device=self.device, dtype=torch.float32)

        self.cross_attn = CrossAttention(
            query_dim=repr_dim,
            key_dim=key_dim,
            hidden_dim=hidden_dim_predictor,
        )
        self.gate_readout = ScaleGateReadout(hidden_dim_predictor)

    def forward(self, obs_enc, V_stacked, critic_features):
        B, critic_num = V_stacked.shape

        query = obs_enc.unsqueeze(1)  # [B, 1, repr_dim]
        V_stacked_reshaped = V_stacked.unsqueeze(-1)  # [B, critic_num, 1]
        gammas = self.gammas_tensor.view(1, critic_num, 1).repeat(B, 1, 1)

        # 拼接特征: [B, critic_num, feature_dim + 2]
        key_value = torch.cat([critic_features, V_stacked_reshaped, gammas], dim=-1)

        context, keys = self.cross_attn(query, key_value)
        return self.gate_readout(context, keys)


class DrQV2Agent(CascadeAgent):
    implementation_tag = "dual_gate_private_scale_context_v1"

    def __init__(self, obs_shape, action_shape, device, lr, feature_dim, hidden_dim,
                 critic_target_tau, num_expl_steps, update_every_steps,
                 stddev_schedule, stddev_clip, use_tb, nstep=3, gammas=None,
                 consistency_horizon=None, consistency_weight=1.0):
        self.device, self.critic_target_tau = device, critic_target_tau
        self.num_expl_steps, self.update_every_steps = num_expl_steps, update_every_steps
        self.stddev_schedule, self.stddev_clip, self.use_tb = stddev_schedule, stddev_clip, use_tb
        self.nstep = int(nstep)
        self.consistency_horizon = int(consistency_horizon or nstep)
        if self.nstep < 1 or self.consistency_horizon != self.nstep:
            raise ValueError("DrQ-v2 consistency follows its native n-step target window")
        self.gammas = list(gammas or [.5, .8120, .9293, .9734, .99])
        if len(self.gammas) < 2 or any(not 0 <= g < 1 for g in self.gammas):
            raise ValueError("Use at least two discounts in [0, 1)")
        if any(a >= b for a, b in zip(self.gammas, self.gammas[1:])):
            raise ValueError("gammas must be strictly increasing")
        self.num_scales = len(self.gammas)
        self.consistency_weight = float(consistency_weight)
        if self.consistency_weight < 0:
            raise ValueError("consistency_weight must be nonnegative")
        self.shared_feature_grad = "all_scales"
        self.residual_head = "private_two_layer_mlp"
        self.attention_dim = int(hidden_dim)
        self.encoder = Encoder(obs_shape).to(device)
        self.actor = Actor(self.encoder.repr_dim, action_shape, feature_dim, hidden_dim).to(device)
        self.critic = Critic(self.encoder.repr_dim, action_shape, feature_dim, hidden_dim,
                             self.num_scales).to(device)
        self.critic_target = Critic(self.encoder.repr_dim, action_shape, feature_dim, hidden_dim,
                                    self.num_scales).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.q_weight_predictor = QWeightPredictor(
            self.num_scales, hidden_dim, feature_dim, hidden_dim + 2, device, self.gammas).to(device)
        self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.q_weight_opt = torch.optim.Adam(self.q_weight_predictor.parameters(), lr=lr)
        self.aug = RandomShiftsAug(pad=4)
        self.train()
        self.critic_target.train()

    def train(self, training=True):
        super().train(training)
        self.q_weight_predictor.train(training)

    def update_critic(self, obs, action, step_rewards, step_not_dones, next_obs, step):
        metrics = dict()

        with torch.no_grad():
            stddev = utils.schedule(self.stddev_schedule, step)
            dist = self.actor(next_obs, stddev)
            next_action = dist.sample(clip=self.stddev_clip)
            
            target_Q1_res, target_Q2_res = self.critic_target(next_obs, next_action)
            
            target_Q1_bases = torch.cumsum(target_Q1_res, dim=1)
            target_Q2_bases = torch.cumsum(target_Q2_res, dim=1)
            target_V_bases = torch.min(target_Q1_bases, target_Q2_bases)
            
            N_steps = step_rewards.shape[1]
            td_targets_list = []
            
            for i in range(self.num_scales):
                gamma = self.gammas[i]
                G = target_V_bases[:, i] 
                for t in reversed(range(N_steps)):
                    G = step_rewards[:, t] + gamma * step_not_dones[:, t] * G
                td_targets_list.append(G)
                
            td_targets = torch.stack(td_targets_list, dim=1) 

        Q1_res, Q2_res = self.critic(obs, action)
        curr_q1_base = torch.zeros_like(Q1_res[:, 0])
        curr_q2_base = torch.zeros_like(Q2_res[:, 0])
        critic_loss = 0

        for i in range(self.num_scales):
            if i == 0:
                res_target_1 = td_targets[:, 0]
                res_target_2 = td_targets[:, 0]
            else:
                res_target_1 = td_targets[:, i] - curr_q1_base.detach()
                res_target_2 = td_targets[:, i] - curr_q2_base.detach()

            loss1 = F.mse_loss(Q1_res[:, i], res_target_1, reduction='none') 
            loss2 = F.mse_loss(Q2_res[:, i], res_target_2, reduction='none')
            
            critic_loss += (loss1.mean() + loss2.mean())
            
            curr_q1_base = curr_q1_base.detach() + Q1_res[:, i]
            curr_q2_base = curr_q2_base.detach() + Q2_res[:, i]

        residual_loss = critic_loss
        consistency_target = td_targets[:, 1:] - td_targets[:, :-1]
        error1 = Q1_res[:, 1:] - consistency_target
        error2 = Q2_res[:, 1:] - consistency_target
        consistency_loss = error1.square().mean(0).sum() + error2.square().mean(0).sum()
        critic_loss = residual_loss + self.consistency_weight * consistency_loss
        with torch.no_grad():
            error = (error1.square() + error2.square()) / 2
            probe = 1 / (1 + error)
            probe = torch.cat((torch.ones_like(probe[:, :1]), probe), dim=1)
        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.encoder_opt.step()
        if self.use_tb:
            metrics.update(
                critic_loss=critic_loss.item(), residual_loss=residual_loss.item(),
                consistency_loss=consistency_loss.item(),
                critic_q1=Q1_res[:, 0].mean().item(), critic_q2=Q2_res[:, 0].mean().item(),
                critic_target_q=target_V_bases[:, 0].mean().item(), probe_error_mean=error.mean().item(),
                lambda_probe_mean=probe[:, 1:].mean().item())
        return metrics, probe.detach()

    def update_actor(self, obs, probe, step):
        obs = obs.detach()
        dist = self.actor(obs, utils.schedule(self.stddev_schedule, step))
        action = dist.sample(clip=self.stddev_clip)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        q1, q2, features = self.critic(obs, action, return_features=True)
        with torch.no_grad():
            state = self.critic.trunk(obs)
            values = torch.minimum(q1.cumsum(1), q2.cumsum(1))
        attention = self.q_weight_predictor(state, values, features.detach())
        combined = torch.minimum(probe.detach(), attention)
        # Original recursive minimum, with the manuscript's fixed base coefficient.
        gates = [torch.ones_like(combined[:, :1])]
        for index in range(1, self.num_scales):
            gates.append(torch.minimum(gates[-1], combined[:, index:index + 1]))
        gates = torch.cat(gates, dim=1)
        q1_fused = (gates * q1).sum(1)
        q2_fused = (gates * q2).sum(1)
        actor_loss = -torch.minimum(q1_fused, q2_fused).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        self.q_weight_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        self.q_weight_opt.step()
        metrics = {}
        if self.use_tb:
            weights = torch.cat((gates[:, :-1] - gates[:, 1:], gates[:, -1:]), dim=1)
            metrics.update(
                actor_loss=actor_loss.item(), actor_logprob=log_prob.mean().item(),
                actor_ent=dist.entropy().sum(-1).mean().item(),
                lambda_attn_mean=attention[:, 1:].mean().item(),
                lambda_combined_mean=gates[:, 1:].mean().item(),
                gate_last_mean=gates[:, -1].mean().item(),
                fused_q=torch.minimum(q1_fused, q2_fused).mean().item())
            for index in range(self.num_scales):
                metrics["gate_" + str(index + 1)] = gates[:, index].mean().item()
                metrics["weight_" + str(index + 1)] = weights[:, index].mean().item()
        return metrics
