import numpy as np
import torch
import torch.nn.functional as F

from tdmpc2.common import math
from tdmpc2.common.scale import RunningScale
from tdmpc2.models.paper import WorldModel
from tdmpc2.common.temporal import finite_targets, consistency_error, dual_gate


class TDMPC2:
    """
    Native TD-MPC2 with cascaded residual critics and dual-track gating.
    Targets and probes use linear values. Both critic losses use two-hot cross-entropy.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))

        self.model = WorldModel(cfg).to(self.device)
        self.optim = torch.optim.Adam(
            [
                {
                    "params": self.model._encoder.parameters(),
                    "lr": self.cfg.lr * self.cfg.enc_lr_scale,
                },
                {"params": self.model._dynamics.parameters()},
                {"params": self.model._reward.parameters()},
                {"params": self.model._Qs.parameters()},
                {
                    "params": self.model._task_emb.parameters()
                    if self.cfg.multitask
                    else []
                },
            ],
            lr=self.cfg.lr,
        )
        self.pi_optim = torch.optim.Adam(
            list(self.model._pi.parameters()) + list(self.model.attention_parameters()), lr=self.cfg.lr, eps=1e-5
        )
        self.model.eval()
        self.scale = RunningScale(cfg)
        self.cfg.iterations += 2 * int(
            cfg.action_dim >= 20
        )  
        
        self.plan_horizon = self.cfg.horizon
        self.consistency_horizon = int(cfg.get("consistency_horizon", 5))
        self.consistency_tail_uses_target = (
            bool(cfg.get("dmcontrol_consistency_target_q", False))
            or str(cfg.get("task", "")).startswith("humanoid_")
        )
        if self.consistency_horizon < 1:
            raise ValueError("consistency_horizon must be positive")
        self.num_scales = int(cfg.num_scales)
        if self.num_scales < 1:
            raise ValueError("num_scales must be positive")
        if cfg.multitask:
            native = [self._get_discount(x) for x in cfg.episode_lengths]
            if not np.allclose(native, native[0]):
                raise ValueError("This multi-scale adapter requires a common discount across joint tasks")
            self.discount = torch.tensor(native, device=self.device)
            gamma_max = native[0]
        else:
            self.discount = self._get_discount(cfg.episode_length)
            gamma_max = self.discount
        if self.num_scales == 1:
            self.discounts = torch.tensor([gamma_max], device=self.device)
        else:
            horizons = torch.logspace(np.log10(2.0), np.log10(1.0 / (1.0 - gamma_max)),
                                      steps=self.num_scales, device=self.device)
            self.discounts = 1.0 - 1.0 / horizons

    def _get_discount(self, episode_length):
        frac = episode_length / self.cfg.discount_denom
        return min(
            max((frac - 1) / (frac), self.cfg.discount_min), self.cfg.discount_max
        )

    def save(self, fp):
        state = {"model": self.model.state_dict()}
        torch.save(state, fp)

    def load(self, fp):
        state_dict = fp if isinstance(fp, dict) else torch.load(fp)
        self.model.load_state_dict(state_dict["model"])

    @torch.no_grad()
    def act(self, obs, t0=False, eval_mode=False, task=None):
        obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
        if task is not None:
            task = torch.tensor([task], device=self.device)
        z = self.model.encode(obs, task)
        if self.cfg.mpc:
            a = self.plan(z, t0=t0, eval_mode=eval_mode, task=task)
        else:
            a = self.model.pi(z, task)[int(not eval_mode)][0]
        return a.cpu()

    @torch.no_grad()
    def _td_target(self, next_z, reward, task):
        # 确保传入的 reward 是纯净的
        if reward.ndim == next_z.ndim and reward.shape[-1] == 1:
            reward = reward.squeeze(-1)
            
        pi = self.model.pi(next_z, task)[1]
        members = np.random.choice(self.cfg.num_q, 2, replace=False)
        logits = self.model.Q(next_z, pi, task, return_type="all", target=True, members=members)
        qs_scalars = torch.stack([math.two_hot_inv(member_logits, self.cfg) for member_logits in logits])
        if qs_scalars.shape[-1] == 1:
            qs_scalars = qs_scalars.squeeze(-1)

        targets = []
        current_next_q_ensemble = torch.zeros_like(qs_scalars[..., 0])

        for i in range(self.num_scales):
            # 组内正常的残差加法：重构出当前尺度 i 的总价值
            current_next_q_ensemble = current_next_q_ensemble + qs_scalars[..., i]
            
            # 组外做双 Q 取小保护：在重构后的总价值上取小
            q_min_k = torch.min(current_next_q_ensemble[0], current_next_q_ensemble[1])
            
            gamma_i = self.discounts[i]
            targets.append(reward + gamma_i * q_min_k)
            
        return torch.stack(targets)

    @torch.no_grad()
    def _consistency_projection(self, z, first_action, task):
        horizon = self.consistency_horizon
        values, rewards = [], []
        action = first_action
        for step in range(horizon + 1):
            if step == 0 or step == horizon:
                residuals = math.two_hot_inv(
                    self.model.Q(z, action, task, return_type='all'), self.cfg).squeeze(-1)
                values.append(residuals.cumsum(-1))
            else:
                # The returned target uses Q only at the two rollout endpoints.
                values.append(torch.zeros_like(values[0]))
            if step < horizon:
                rewards.append(math.two_hot_inv(
                    self.model.reward(z, action, task), self.cfg).squeeze(-1))
                z = self.model.next(z, action, task)
                action = self.model.pi(z, task)[1]
        values = torch.stack(values)
        rewards = torch.stack(rewards)[:, None].expand(-1, self.cfg.num_q, -1)
        targets = finite_targets(values, rewards, self.discounts, horizon)
        return values[0], targets[0]

    @torch.no_grad()
    def _probe_error(self, z, first_action, task):
        values, targets = self._consistency_projection(z, first_action, task)
        values, targets = values.mean(0), targets.mean(0)
        return consistency_error(values, targets), values.transpose(0, 1)

    def _compute_gates(self, z, action, task, q_idx=None):
        if self.num_scales == 1:
            return torch.ones(1, z.shape[0], device=z.device)
        error, values = self._probe_error(z, action, task)
        q_idx = np.random.randint(self.cfg.num_q) if q_idx is None else q_idx
        attention = self.model.get_attn_lambda(z, action, task, self.discounts,
            values, q_idx=q_idx)
        self._last_probe_error_mean = error[..., 1:].detach().mean()
        self._last_probe_mean = (1 / (1 + error))[..., 1:].mean().detach()
        return dual_gate(error, attention).transpose(0, 1)

    @torch.no_grad()
    def _compute_root_lambda(self, z_root, task):
        # Called once per MPPI root; these weights stay fixed for its tree.
        if self.num_scales == 1:
            gates = torch.ones(1, z_root.shape[0], device=z_root.device)
        else:
            first_action = self.model.pi(z_root, task)[1]
            gates = self._compute_gates(z_root, first_action, task)
        self._last_mppi_lambdas = gates.detach()
        return gates


    @torch.no_grad()
    def _estimate_value(self, z, actions, task, root_lambdas):
        # 1. 显式推演收集 plan_horizon 步内的奖励序列 (信任区)
        rewards = []
        current_z = z
        for t in range(self.plan_horizon):
            reward = math.two_hot_inv(self.model.reward(current_z, actions[t], task), self.cfg)
            if reward.shape[-1] == 1:
                reward = reward.squeeze(-1)
            current_z = self.model.next(current_z, actions[t], task)
            rewards.append(reward)

        # 到达 MPPI 规划的叶节点
        leaf_z = current_z

        # 【核心重构】：所有叶节点使用统一的 Policy 采样动作，进行绝对公平的 Q 评估
        a_leaf = self.model.pi(leaf_z, task)[1]
        members = np.random.choice(self.cfg.num_q, 2, replace=False)
        logits = self.model.Q(leaf_z, a_leaf, task, return_type="all", members=members)
        qs_res_scalars = torch.stack([math.two_hot_inv(member_logits, self.cfg) for member_logits in logits])
        if qs_res_scalars.shape[-1] == 1:
            qs_res_scalars = qs_res_scalars.squeeze(-1)

        # =========================================================
        # 2. 统一重构：用根节点的 root_lambdas 公平地截断所有分支的残差
        # =========================================================
        q_fused_ensemble = qs_res_scalars[:, :, 0] 
        
        for i in range(1, self.num_scales):
            # 将 root_lambdas 展开为 [1, 1] 以完美适配 [num_q, batch_size] 广播
            lam_i = root_lambdas[i].detach().view(1, 1) 
            q_fused_ensemble = q_fused_ensemble + lam_i * qs_res_scalars[:, :, i]
            
        # =========================================================
        # 3. 按照原版 TD-MPC2 逻辑：软融合双 Q 取平均 (Average)
        # 规划时取平均，避免动作分布过度悲观，保持探索性
        # =========================================================
        q_max_scale = (q_fused_ensemble[0] + q_fused_ensemble[1]) / 2.0
        
        # =========================================================
        # 4. 使用最大的 gamma 计算总回报 
        # =========================================================
        G_max = 0
        discount_t = 1.0
        gamma_max = self.discounts[-1]
        
        for t in range(self.plan_horizon):
            G_max += discount_t * rewards[t]
            discount_t *= gamma_max
            
        G_max += discount_t * q_max_scale

        return G_max.unsqueeze(-1)

    @torch.no_grad()
    def plan(self, z, t0=False, eval_mode=False, task=None):
        # =========================================================
        # 【新增】：在复制 z 之前，先利用干净的单态根节点计算全局门控
        # =========================================================
        root_lambdas = self._compute_root_lambda(z, task)

        if self.cfg.num_pi_trajs > 0:
            pi_actions = torch.empty(
                self.plan_horizon,
                self.cfg.num_pi_trajs,
                self.cfg.action_dim,
                device=self.device,
            )
            _z = z.repeat(self.cfg.num_pi_trajs, 1)
            for t in range(self.plan_horizon - 1):
                pi_actions[t] = self.model.pi(_z, task)[1]
                _z = self.model.next(_z, pi_actions[t], task)
            pi_actions[-1] = self.model.pi(_z, task)[1]

        z = z.repeat(self.cfg.num_samples, 1)
        mean = torch.zeros(self.plan_horizon, self.cfg.action_dim, device=self.device)
        
        std = self.cfg.max_std * torch.ones(
            self.plan_horizon, self.cfg.action_dim, device=self.device
        )
        
        if not t0 and hasattr(self, "_prev_mean"):
            mean[:-1] = self._prev_mean[1:]
        actions = torch.empty(
            self.plan_horizon,
            self.cfg.num_samples,
            self.cfg.action_dim,
            device=self.device,
        )
        if self.cfg.num_pi_trajs > 0:
            actions[:, : self.cfg.num_pi_trajs] = pi_actions

        for _ in range(self.cfg.iterations):
            actions[:, self.cfg.num_pi_trajs :] = (
                mean.unsqueeze(1)
                + std.unsqueeze(1)
                * torch.randn(
                    self.plan_horizon,
                    self.cfg.num_samples - self.cfg.num_pi_trajs,
                    self.cfg.action_dim,
                    device=std.device,
                )
            ).clamp(-1, 1)
            
            if self.cfg.multitask:
                actions = actions * self.model._action_masks[task]

            # =========================================================
            # 【修改】：把计算好的 root_lambdas 传进去
            # =========================================================
            value = self._estimate_value(z, actions, task, root_lambdas).nan_to_num_(0)
            
            elite_idxs = torch.topk(
                value.squeeze(1), self.cfg.num_elites, dim=0
            ).indices
            elite_value, elite_actions = value[elite_idxs], actions[:, elite_idxs]

            max_value = elite_value.max(0)[0]
            score = torch.exp(self.cfg.temperature * (elite_value - max_value))
            score /= score.sum(0)
            mean = torch.sum(score.unsqueeze(0) * elite_actions, dim=1) / (
                score.sum(0) + 1e-9
            )
            
            std = torch.sqrt(
                torch.sum(
                    score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2, dim=1
                )
                / (score.sum(0) + 1e-9)
            ).clamp_(self.cfg.min_std, self.cfg.max_std)
            
            if self.cfg.multitask:
                mean = mean * self.model._action_masks[task]
                std = std * self.model._action_masks[task]

        score = score.squeeze(1).cpu().numpy()
        actions = elite_actions[:, np.random.choice(np.arange(score.shape[0]), p=score)]
        self._prev_mean = mean
        a, std = actions[0], std[0]
        
        if not eval_mode:
            a += std * torch.randn(self.cfg.action_dim, device=std.device)
            
        return a.clamp_(-1, 1)

    def update_pi(self, zs, task, inst_lambdas=None):
        self.pi_optim.zero_grad(set_to_none=True)
        self.model.track_q_grad(False)
        
        _, pis, log_pis, _ = self.model.pi(zs, task)
        
        # Keep the attention draw before the actor ensemble draw.
        q_idx_attn = np.random.randint(self.cfg.num_q) if inst_lambdas is None else None
        members = np.random.choice(self.cfg.num_q, 2, replace=False)
        residual_logits = self.model.Q(zs, pis, task, return_type="all", members=members)
        qs_res_scalars_all = torch.stack([
            math.two_hot_inv(logits, self.cfg) for logits in residual_logits
        ])
        if qs_res_scalars_all.shape[-1] == 1:
            qs_res_scalars_all = qs_res_scalars_all.squeeze(-1)
            
        # 3. 组内独立残差累加（强制对齐维度以彻底杜绝广播崩溃）
        # 确保 q_fused_ensemble 形状为 [num_q, seq_len+1, batch_size]
        q_fused_ensemble = qs_res_scalars_all[..., 0]
        if q_fused_ensemble.ndim == 2:
            # 如果没有 num_q 维度，补充一个
            q_fused_ensemble = q_fused_ensemble.unsqueeze(0)
            
        if inst_lambdas is None:
            gates = [self._compute_gates(zs[t], pis[t], task, q_idx=q_idx_attn)
                     for t in range(zs.shape[0])]
            inst_lambdas = list(torch.stack(gates, dim=1).unbind(0))
        lambdas_to_use = inst_lambdas
    
        # 简化：inst_lambdas 是列表，每个元素形状为 [seq_len+1, batch_size]
        if isinstance(lambdas_to_use, list):
            # 将列表转换为张量: [num_scales, seq_len+1, batch_size]
            lambdas_tensor = torch.stack(lambdas_to_use, dim=0)
        else:
            # ema_lambda 形状: [num_scales]
            lambdas_tensor = lambdas_to_use.view(-1, 1, 1)  # [num_scales, 1, 1]
        
        for i in range(1, self.num_scales):
            lam = lambdas_tensor[i]  # [seq_len+1, batch_size] 或 [1, 1]
            # lam 会自动广播到 [num_q, seq_len+1, batch_size]
            q_fused_ensemble = q_fused_ensemble + lam * qs_res_scalars_all[..., i]
            
        # =========================================================
        # 4. 组外双 Q 融合：依照原版更新 Policy 时取平均 (Average)
        # 保证梯度平滑且无偏，避免 Actor 陷入保守的局部最优
        # =========================================================
        q_fused = (q_fused_ensemble[0] + q_fused_ensemble[1]) / 2.0
            
        raw_q_mag = q_fused.abs().mean()
            
        self.scale.update(q_fused[0])
        q_fused = self.scale(q_fused)

        # 衰减因子计算
        rho = torch.pow(self.cfg.rho, torch.arange(len(q_fused), device=self.device))
        
        if log_pis.ndim > q_fused.ndim:
            log_pis = log_pis.squeeze(-1)
        
        pi_loss = ((self.cfg.entropy_coef * log_pis - q_fused).mean(dim=1) * rho).mean()
        current_entropy = -log_pis.mean()
        
        pi_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.pi_optim.param_groups[0]['params'], self.cfg.grad_clip_norm
        )
        self.pi_optim.step()
        self.model.track_q_grad(True)

        return {
            "pi_loss": pi_loss.item(),
            "entropy": current_entropy.item(), 
            "raw_q_mag": raw_q_mag.item()  
        }

    def _batched_critic_losses(self, logits, reward_logits, td_targets, residuals,
                               rewards, projection_target, valid, steps,
                               consistency_weight):
        """Batch deterministic loss arithmetic; preserve all network/RNG calls."""
        members, _, batch, scales, bins = logits.shape
        weights = logits.new_tensor([self.cfg.rho ** t for t in range(steps)])
        with torch.no_grad():
            current = residuals[:, :steps]
            anchors = torch.stack(
                [torch.zeros_like(current[..., 0])] +
                [current[..., :k].sum(-1) for k in range(1, scales)], dim=-1)
            targets = td_targets.permute(1, 2, 0).unsqueeze(0) - anchors
        td_error = math.soft_ce(
            logits.reshape(-1, bins), targets.detach().reshape(-1, 1), self.cfg
        ).reshape(members, steps, batch, scales)
        value_loss = (td_error.mean(2).permute(1, 0, 2) * weights[:, None, None]).sum()
        reward_error = math.soft_ce(
            reward_logits.reshape(-1, reward_logits.shape[-1]),
            rewards.reshape(-1, 1), self.cfg
        ).reshape(steps, batch)
        reward_loss = (reward_error.mean(1) * weights).sum()
        auxiliary_track = logits.new_zeros(())
        if scales > 1:
            positions = 1  # Root consistency target.
            errors = self._projection_loss(
                logits[:, :positions, :, 1:], projection_target.permute(1, 2, 0)
            )
            if valid is None:
                auxiliary = errors.permute(1, 3, 0, 2).reshape(
                    positions, scales - 1, -1).mean(-1)
            else:
                mask = valid[:positions].to(dtype=errors.dtype)
                numerator = (errors * mask[None, :, :, None]).permute(1, 3, 0, 2).reshape(
                    positions, scales - 1, -1).sum(-1)
                denominator = (mask.sum(-1) * members).clamp_min(1.0)
                auxiliary = numerator / denominator[:, None]
            weighted_auxiliary = auxiliary * weights[:positions, None]
            value_loss = value_loss + (consistency_weight * members * weighted_auxiliary).sum()
            auxiliary_track = weighted_auxiliary.detach().sum()
        return reward_loss, value_loss, auxiliary_track

    def _projection_loss(self, logits, target):
        """Per-member errors for one common, detached scalar projection."""
        target = target.detach().expand(logits.shape[:-1])
        return math.soft_ce(
            logits.reshape(-1, logits.shape[-1]), target.reshape(-1, 1), self.cfg
        ).reshape(target.shape)

    def update(self, buffer):
        if hasattr(buffer, "sample_with_consistency"):
            obs, action, reward, task, consistency_valid = buffer.sample_with_consistency()
        else:
            obs, action, reward, task = buffer.sample()
            consistency_valid = None
        native_steps = int(self.cfg.horizon)
        
        if reward.shape[-1] == 1:
            reward = reward.squeeze(-1)

        seq_len = action.shape[0]
        consistency_horizon = self.consistency_horizon
        replay_steps = max(native_steps, consistency_horizon)
        if seq_len != replay_steps:
            raise ValueError("Replay window does not cover the selected consistency positions")

        with torch.no_grad():
            next_z = self.model.encode(obs[1:native_steps + 1], task)
            td_targets = self._td_target(next_z, reward[:native_steps], task)

        self.optim.zero_grad(set_to_none=True)
        self.pi_optim.zero_grad(set_to_none=True)
        self.model.train()

        zs = torch.empty(
            seq_len + 1,
            self.cfg.batch_size,
            self.cfg.latent_dim,
            device=self.device,
        )
        z = self.model.encode(obs[0], task)
        zs[0] = z
        consistency_loss = 0
        for t in range(native_steps):
            z = self.model.next(z, action[t], task)
            consistency_loss += F.mse_loss(z, next_z[t]) * self.cfg.rho**t
            zs[t + 1] = z
        # The remaining replay actions supply only the detached projection targets.
        with torch.no_grad():
            for t in range(native_steps, seq_len):
                z = self.model.next(z, action[t], task)
                zs[t + 1] = z

        train_latents = zs[:native_steps]
        train_actions = action[:native_steps]
        qs_res_logits = self.model.Q(train_latents, train_actions, task, return_type="all", isolate_critic=True)
        reward_preds = self.model.reward(train_latents, train_actions, task)
            
        with torch.no_grad():
            projection_logits = qs_res_logits.detach()
            projection_rewards = reward_preds.detach()
            if seq_len > native_steps:
                extra_latents = zs[native_steps:-1]
                extra_actions = action[native_steps:]
                # Keep the dropout draw for seeded updates. Only the endpoint Q is used.
                self.model.consume_Q_dropout(extra_latents, extra_actions, task)
                extra_rewards = self.model.reward(extra_latents, extra_actions, task)
                projection_rewards = torch.cat((projection_rewards, extra_rewards), dim=0)

            last_action = self.model.pi(zs[-1], task)[1]
            all_residuals = math.two_hot_inv(projection_logits, self.cfg).squeeze(-1)
            if self.consistency_tail_uses_target:
                # Position t projects from its own endpoint t + H.
                first_endpoint = consistency_horizon
                stop_endpoint = first_endpoint + 1
                interior_stop = min(stop_endpoint, seq_len)
                full_bases = all_residuals.new_zeros(
                    (all_residuals.shape[0], seq_len + 1, *all_residuals.shape[2:])
                )
                if first_endpoint < interior_stop:
                    endpoint_res = self.model.Q(
                        zs[first_endpoint:interior_stop], action[first_endpoint:interior_stop],
                        task, return_type="all", target=True,
                    )
                    full_bases[:, first_endpoint:interior_stop] = (
                        math.two_hot_inv(endpoint_res, self.cfg).squeeze(-1).cumsum(-1)
                    )
                if stop_endpoint > seq_len:
                    tail_res = self.model.Q(
                        zs[-1], last_action, task, return_type="all", target=True,
                    )
                    full_bases[:, -1] = math.two_hot_inv(tail_res, self.cfg).squeeze(-1).cumsum(-1)
            else:
                tail_res = self.model.Q(zs[-1], last_action, task, return_type="all")
                tail_res = math.two_hot_inv(tail_res, self.cfg).squeeze(-1)
                value_bases = all_residuals.cumsum(-1)
                if seq_len > native_steps:
                    interior = value_bases.new_zeros(
                        (value_bases.shape[0], seq_len - native_steps, *value_bases.shape[2:])
                    )
                    value_bases = torch.cat((value_bases, interior), dim=1)
                full_bases = torch.cat((value_bases, tail_res.cumsum(-1)[:, None]), dim=1)
            ensemble_bases = full_bases.mean(dim=0)
            rew = math.two_hot_inv(projection_rewards, self.cfg).squeeze(-1)
            projected = finite_targets(
                ensemble_bases, rew, self.discounts, consistency_horizon
            )[:1]
            P_target = (projected[..., 1:] - projected[..., :-1]).permute(2, 0, 1)

        consistency_weight = getattr(self.cfg, 'consistency_weight', 1.0) 
        
        reward_loss, value_loss, value_aux_loss_track = self._batched_critic_losses(
            qs_res_logits, reward_preds, td_targets, all_residuals,
            reward[:native_steps], P_target, consistency_valid, native_steps,
            consistency_weight,
        )

        consistency_loss *= 1 / native_steps
        reward_loss *= 1 / native_steps
        value_loss *= 1 / (native_steps * self.num_scales * self.cfg.num_q)
        
        total_loss = (
            self.cfg.consistency_coef * consistency_loss
            + self.cfg.reward_coef * reward_loss
            + self.cfg.value_coef * value_loss
        )

        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.grad_clip_norm
        )
        self.optim.step()

        pi_info = self.update_pi(zs[:native_steps + 1].detach(), task)

        self.model.soft_update_target_Q()
        self.model.eval()
        
        metrics = {
            "consistency_loss": float(consistency_loss.mean().item()),
            "reward_loss": float(reward_loss.mean().item()),
            "value_loss": float(value_loss.mean().item()),
            "value_aux_loss": float((value_aux_loss_track / native_steps).item()),
            "mppi_lambda_deep": float(self._last_mppi_lambdas[-1].item()) if hasattr(self, "_last_mppi_lambdas") else 1.0,
            "mppi_lambda_mean": float(self._last_mppi_lambdas.mean().item()) if hasattr(self, "_last_mppi_lambdas") else 1.0,
            "pi_loss": pi_info.get("pi_loss", 0.0),
            "entropy": pi_info.get("entropy", 0.0),
            "raw_q_mag": pi_info.get("raw_q_mag", 0.0),
            "total_loss": float(total_loss.mean().item()),
            "grad_norm": float(grad_norm),
            "pi_scale": float(self.scale.value),
            "system_uncertainty": float(1.0 - self._last_mppi_lambdas[-1].mean().item()) if hasattr(self, "_last_mppi_lambdas") else 0.0
        }
        if hasattr(self, "_last_probe_error_mean"):
            metrics.update(probe_error_mean=self._last_probe_error_mean.item(),
                           lambda_probe_mean=self._last_probe_mean.item())
        return metrics