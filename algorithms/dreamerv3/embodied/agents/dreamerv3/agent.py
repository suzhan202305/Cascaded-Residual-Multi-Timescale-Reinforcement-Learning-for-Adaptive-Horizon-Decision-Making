import embodied
import jax
import jax.numpy as jnp
import numpy as np
import ruamel.yaml as yaml
from tensorflow_probability.substrates import jax as tfp

tfd = tfp.distributions
f32 = jnp.float32
tree_map = jax.tree_util.tree_map
sg = lambda x: tree_map(jax.lax.stop_gradient, x)
is_list = lambda x: isinstance(x, list)

import logging

logger = logging.getLogger()

# ==========================================
# [新增] 对称对数与指数变换 (Symlog & Symexp)
# ==========================================
def symlog(x):
    return jnp.sign(x) * jnp.log(jnp.abs(x) + 1.0)

def symexp(x):
    return jnp.sign(x) * (jnp.exp(jnp.abs(x)) - 1.0)

def get_log_spaced_horizons(gamma_min=0.5, gamma_max=0.997, n_scales=5):
    H_min = 1.0 / (1.0 - gamma_min)
    H_max = 1.0 / (1.0 - gamma_max)
    
    H_log_spaced = np.logspace(np.log10(H_min), np.log10(H_max), num=n_scales)
    
    # 转换为 Python float 列表，方便 JAX 编译
    return [float(h) for h in H_log_spaced]

class CheckTypesFilter(logging.Filter):
    def filter(self, record):
        return "check_types" not in record.getMessage()


logger.addFilter(CheckTypesFilter())

from . import behaviors
from . import jaxagent
from . import jaxutils
from .temporal import finite_targets, consistency_error, dual_gate, fuse
from . import nets
from . import ninjax as nj

# from . import ssm


@jaxagent.Wrapper
class Agent(nj.Module):
    configs = yaml.YAML(typ="safe").load(
        (embodied.Path(__file__).parent / "configs.yaml").read()
    )

    def __init__(self, obs_space, act_space, config):
        print("!!! Agent Initializing !!!") # 看看这行能不能打印出来
        self.obs_space = {
            k: v for k, v in obs_space.items() if not k.startswith("log_")
        }
        self.act_space = {k: v for k, v in act_space.items() if k != "reset"}
        self.config = config
        self.wm = WorldModel(self.obs_space, self.act_space, config, name="wm")
        self.task_behavior = getattr(behaviors, config.task_behavior)(
            self.wm, self.act_space, self.config, name="task_behavior"
        )
        if config.expl_behavior == "None":
            self.expl_behavior = self.task_behavior
        else:
            self.expl_behavior = getattr(behaviors, config.expl_behavior)(
                self.wm, self.act_space, self.config, name="expl_behavior"
            )
        print("!!! Agent Ready, Starting Prefill !!!")

    def policy_initial(self, batch_size):
        return (
            self.wm.initial(batch_size),
            self.task_behavior.initial(batch_size),
            self.expl_behavior.initial(batch_size),
        )

    def train_initial(self, batch_size):
        return self.wm.initial(batch_size)

    def policy(self, obs, carry, mode="train"):
        carry = tree_map(
            lambda x: jnp.stack(x, 0) if isinstance(x, list) else x,
            carry,
            is_leaf=is_list,
        )
        self.config.jax.jit and embodied.print("Tracing policy function", "yellow")
        obs = self.preprocess(obs)
        (prev_state, prev_action), task_state, expl_state = carry
        embed = self.wm.encoder(obs, batchdims=1)
        carry = self.wm.rssm.obs_step(prev_state, prev_action, embed, obs["is_first"])
        task_act, task_state = self.task_behavior.policy(carry, task_state)
        expl_act, expl_state = self.expl_behavior.policy(carry, expl_state)
        act = {"eval": task_act, "explore": expl_act, "train": task_act}[mode]
        carry = ((carry, act), task_state, expl_state)
        act = {
            k: jnp.argmax(act[k], -1).astype(jnp.int32) if s.discrete else act[k]
            for k, s in self.act_space.items()
        }
        return act, carry

    def train(self, data, carry, train_wm=True, train_ac=True, ignore_inputs=()):
        self.config.jax.jit and embodied.print("Tracing train function", "yellow")
        data = self.preprocess(data)
        for key in ignore_inputs:
            data[key] = jnp.zeros_like(data[key])
        metrics = {}
        if train_wm:
            outs, carry, mets = self.wm.train(data, carry, ignore_inputs)
            metrics.update(mets)
        else:
            _, outs, carry = self.wm.observe(data, carry)
        if train_ac:
            context = {**data, **outs}
            start = tree_map(lambda x: x.reshape((-1, *x.shape[2:])), context)
            _, mets = self.task_behavior.train(self.wm.imagine, start, context)
            metrics.update(mets)
            if self.config.expl_behavior != "None":
                _, mets = self.expl_behavior.train(self.wm.imagine, start, context)
                metrics.update({"expl_" + key: value for key, value in mets.items()})
        outs = {}
        return outs, carry, metrics

    def report(self, data):
        self.config.jax.jit and embodied.print("Tracing report function", "yellow")
        data = self.preprocess(data)
        report = {}
        report.update(self.wm.report(data))
        mets = self.task_behavior.report(data)
        report.update({f"task_{k}": v for k, v in mets.items()})
        if self.expl_behavior is not self.task_behavior:
            mets = self.expl_behavior.report(data)
            report.update({f"expl_{k}": v for k, v in mets.items()})
        return report

    def preprocess(self, obs):
        spaces = {**self.obs_space, **self.act_space}
        result = {}
        for key, value in obs.items():
            if key.startswith("log_") or key in ("reset", "key", "id"):
                continue
            space = spaces[key]
            if key in self.act_space and space.discrete:
                value = jax.nn.one_hot(value, int(space.high))
            if len(space.shape) >= 3 and space.dtype == jnp.uint8:
                value = jaxutils.cast_to_compute(value) / 255.0
            result[key] = value
        result["cont"] = 1.0 - result["is_terminal"].astype(f32)
        return result


class WorldModel(nj.Module):
    def __init__(self, obs_space, act_space, config):
        self.obs_space = obs_space
        self.act_space = act_space
        self.config = config
        self.encoder = nets.MultiEncoder(obs_space, **config.encoder, name="enc")
        if config.rssm_type == "rssm":
            self.rssm = nets.RSSM(**config.rssm, name="rssm")
        else:
            raise NotImplementedError(config.rssm_type)
        self.heads = {
            "decoder": nets.MultiDecoder(obs_space, **config.decoder, name="dec"),
            "reward": nets.MLP((), **config.reward_head, name="rew"),
            "cont": nets.MLP((), **config.cont_head, name="cont"),
        }

        self.opt = jaxutils.Optimizer(name="model_opt", **config.model_opt)
        scales = self.config.loss_scales.copy()
        cnn = scales.pop("dec_cnn")
        mlp = scales.pop("dec_mlp")
        scales.update({k: cnn for k in self.heads["decoder"].cnn_keys})
        scales.update({k: mlp for k in self.heads["decoder"].mlp_keys})
        self.scales = scales

    def initial(self, batch_size):
        bs = batch_size
        latent = self.rssm.initial(bs)
        action = {
            k: jnp.zeros((bs, *v.shape, int(v.high)) if v.discrete else (bs, *v.shape))
            for k, v in self.act_space.items()
        }
        return latent, action

    def train(self, data, carry, ignore_inputs=()):
        modules = [self.encoder, self.rssm, *self.heads.values()]
        
        mets, (outs, carry, metrics) = self.opt(
            modules, self.loss, data, carry, ignore_inputs, has_aux=True
        )
        metrics.update(mets)
        return outs, carry, metrics

    def loss(self, data, carry, ignore_inputs=()):
        metrics = {}
        states, feats, carry = self.observe(data, carry)

        dists = {}
        for name, head in self.heads.items():
            out = head(feats if name in self.config.grad_heads else sg(feats))
            out = out if isinstance(out, dict) else {name: out}
            dists.update(out)
        dists = {k: v for k, v in dists.items() if k not in ignore_inputs}
        losses, stats = self.rssm.loss(states, **self.config.rssm_loss)

        for key, dist in dists.items():
            try:
                loss = -dist.log_prob(data[key].astype(f32))
            except Exception as e:
                raise Exception(f"Error in {key} loss:\n\n{e}.") from e
            assert loss.shape == feats["embed"].shape[:2], (key, loss.shape)
            losses[key] = loss

        for key, dist in dists.items():
            if hasattr(dist, "entropy"):
                metrics[f"{key}_head_entropy"] = dist.entropy().mean()
            if isinstance(dist, tfd.Categorical):
                accuracy = (dist.mode() == data[key]).astype(f32)
                metrics[f"{key}_head_accuracy"] = accuracy.mean()

        scaled = {k: v.mean() * self.scales[k] for k, v in losses.items()}
        model_loss = sum(scaled.values())
        assert model_loss.shape == ()
        out_losses = {f"{k}_loss": v for k, v in losses.items()}
        metrics.update(self._metrics(data, dists, states, stats, losses, model_loss))
        return model_loss, (feats, carry, metrics)

    def observe(self, data, carry):
        embed = self.encoder(data)
        prev_state, prev_action = carry
        prev_acts = {
            k: jnp.concatenate([prev_action[k][:, None], data[k][:, :-1]], 1)
            for k in self.act_space
        }
        states = self.rssm.observe(prev_state, prev_acts, embed, data["is_first"])
        new_state = {k: v[:, -1] for k, v in states.items()}
        new_action = {k: data[k][:, -1] for k in self.act_space}
        carry = (new_state, new_action)
        outs = {**states, "embed": embed}
        return states, outs, carry

    def imagine(self, policy, start, horizon, carry=None):
        carry = carry or {}
        state_keys = list(self.rssm.initial(1).keys())
        state = {k: v for k, v in start.items() if k in state_keys}
        action, carry = policy(state, carry)
        keys = list(state.keys()) + list(action.keys()) + list(carry.keys())
        assert len(set(keys)) == len(keys), ("Colliding keys", keys)

        def step(prev, _):
            state, action, carry = prev
            state = self.rssm.img_step(state, action)
            action, carry = policy(state, carry)
            return state, action, carry

        states, actions, carries = jaxutils.scan(
            step, jnp.arange(horizon), (state, action, carry), self.config.imag_unroll
        )
        states, actions, carries = tree_map(
            lambda traj, first: jnp.concatenate([first[None], traj], 0),
            (states, actions, carries),
            (state, action, carry),
        )
        traj = {**states, **actions, **carries}

        if self.config.imag_cont == "mode":
            cont = self.heads["cont"](traj).mode()
        elif self.config.imag_cont == "mean":
            cont = self.heads["cont"](traj).mean()
        else:
            raise NotImplementedError(self.config.imag_cont)
        first_cont = (1.0 - start["is_terminal"]).astype(f32)
        traj["cont"] = jnp.concatenate([first_cont[None], cont[1:]], 0)
        discount = 1 - 1 / self.config.horizon
        traj["weight"] = jnp.cumprod(discount * traj["cont"], 0) / discount
        return traj

    def report(self, data):
        state = self.initial(len(data["is_first"]))
        report = {}
        report.update(self.loss(data, state)[-1][-1])
        states, _, _ = self.observe(
            {k: v[:6, :5] for k, v in data.items()},
            self.initial(len(data["is_first"][:6])),
        )
        start = {k: v[:, -1] for k, v in states.items()}
        recon = self.heads["decoder"](states)
        prev_acts = {k: data[k][:6, 5 - 1 : -1] for k in self.act_space}
        openl = self.heads["decoder"](self.rssm.imagine(start, prev_acts))
        for key in self.heads["decoder"].cnn_keys:
            truth = data[key][:6].astype(f32)
            model = jnp.concatenate([recon[key].mode()[:, :5], openl[key].mode()], 1)
            error = (model - truth + 1) / 2
            video = jnp.concatenate([truth, model, error], 2)
            report[f"openl_{key}"] = jaxutils.video_grid(video)
        return report

    def _metrics(self, data, dists, states, stats, losses, model_loss):
        metrics = {}
        metrics.update(jaxutils.tensorstats(stats["prior_ent"], "prior_ent"))
        metrics.update(jaxutils.tensorstats(stats["post_ent"], "post_ent"))
        metrics.update({f"{k}_loss_mean": v.mean() for k, v in losses.items()})
        metrics.update({f"{k}_loss_std": v.std() for k, v in losses.items()})
        metrics["model_loss"] = model_loss
        metrics["reward_max_data"] = jnp.abs(data["reward"]).max()
        metrics["reward_max_pred"] = jnp.abs(dists["reward"].mean()).max()
        if "reward" in dists:  # and not self.config.jax.debug_nans:
            stats = jaxutils.balance_stats(dists["reward"], data["reward"], 0.1)
            metrics.update({f"reward_{k}": v for k, v in stats.items()})
        if "cont" in dists:  # and not self.config.jax.debug_nans:
            stats = jaxutils.balance_stats(dists["cont"], data["cont"], 0.5)
            metrics.update({f"cont_{k}": v for k, v in stats.items()})
        return metrics


class VFunction(nj.Module):
    def __init__(self, rewfn, config):
        self.rewfn, self.config = rewfn, config
        self.horizons = get_log_spaced_horizons(n_scales=getattr(config, 'num_scales', 5))
        self.num_scales = len(self.horizons)
        for i in range(self.num_scales):
            net = nets.MLP((), name=f'net_{i}', compute_dtype='float32', **config.critic)
            slow = nets.MLP((), name=f'slow_{i}', compute_dtype='float32', **config.critic, dtype='float32')
            setattr(self, f'net_{i}', net)
            setattr(self, f'slow_{i}', slow)
            setattr(self, f'updater_{i}', jaxutils.SlowUpdater(
                net, slow, config.slow_critic_fraction, config.slow_critic_update,
                name=f'updater_{i}'))
        args = config.critic.copy()
        args.pop('shape', None)
        args.pop('inputs', None)
        args['dist'] = 'mse'
        # Linear decoded values can exceed float16 range before calibration.
        args['compute_dtype'] = 'float32'
        # Critic heads use zero initialization; Q/K/V attention must not inherit
        # it, or all projections can remain stuck at the symmetric zero state.
        args['outscale'] = 1.0
        dim = getattr(config, 'mlp_dim', config.critic.units)
        self._q_proj = nets.MLP((dim,), name='q_proj', inputs=['tensor'], **args)
        self._k_proj = nets.MLP((dim,), name='k_proj', inputs=['tensor'], **args)
        self._v_proj = nets.Linear(dim, name='v_proj', compute_dtype='float32')
        self._gate_hidden = nets.Linear(min(dim, 128), name='gate_hidden', act='tanh',
                                        compute_dtype='float32')
        self._gate_score = nets.Linear(1, name='gate_score', compute_dtype='float32')
        clip_mode = getattr(config, "critic_clip_mode", "global")
        if clip_mode not in ("global", "per_head"):
            raise ValueError(f"Unknown critic clipping mode: {clip_mode}")
        clip_groups = tuple(net.path for net in self._get_nets()) if clip_mode == "per_head" else ()
        self.opt = jaxutils.Optimizer(
            name="critic_opt", clip_groups=clip_groups, **config.critic_opt
        )

    def attention_modules(self):
        return [self._q_proj, self._k_proj, self._v_proj, self._gate_hidden, self._gate_score]

    def compute_attn_lambda(self, traj, features, values):
        query = self._q_proj(sg(traj['deter'][:-1])).mean().astype(jnp.float32)
        tokens = []
        for horizon, feature, value in zip(self.horizons, features, sg(values)):
            value = value[..., None]
            gamma = jnp.full_like(value, 1.0 - 1.0 / horizon)
            tokens.append(jnp.concatenate((sg(feature), value, gamma), axis=-1))
        tokens = jnp.stack(tokens, axis=-2).astype(jnp.float32)
        keys = self._k_proj(tokens, batchdims=tokens.ndim - 1).mean().astype(jnp.float32)
        content = self._v_proj(tokens)
        scores = (query[..., None, :] * keys).sum(-1) / jnp.sqrt(query.shape[-1])
        weights = jax.nn.softmax(scores, axis=-1)
        context = (weights[..., None] * content).sum(-2, keepdims=True)
        context = jnp.broadcast_to(context, keys.shape)
        logits = self._gate_score(self._gate_hidden(jnp.concatenate((context, keys), axis=-1)))
        return jnp.moveaxis(jax.nn.sigmoid(logits[..., 0]), -1, 0)

    def _get_nets(self):
        return [getattr(self, f'net_{i}') for i in range(self.num_scales)]

    def _get_slows(self):
        return [getattr(self, f'slow_{i}') for i in range(self.num_scales)]

    def value_bases(self, traj, slow=False):
        networks = self._get_slows() if slow else self._get_nets()
        residuals = jnp.stack([net(traj).mean() for net in networks])
        # Linear values, including the final bootstrap state. Never treat a
        # residual head's output as a full value estimate.
        return jnp.cumsum(residuals, axis=0)

    def consistency_targets(self, traj, values):
        rewards = self.rewfn(traj).astype(jnp.float32)
        gammas = 1.0 - 1.0 / jnp.asarray(self.horizons)
        targets = finite_targets(jnp.moveaxis(sg(values), 0, -1), rewards,
            gammas, getattr(self.config, 'consistency_horizon', 5),
            sg(traj['cont'][1:]).astype(jnp.float32))
        return jnp.moveaxis(sg(targets), -1, 0)

    def full_consistency_steps(self, traj):
        count = traj['deter'].shape[0] - 1
        horizon = int(getattr(self.config, 'consistency_horizon', 5))
        if not 1 <= horizon <= count:
            raise ValueError('Consistency horizon must fit the imagined trajectory')
        return count - horizon + 1

    def train(self, traj, actor):
        target = sg(self.score(traj, slow=self.config.slow_critic_target)[1])
        mets, metrics = self.opt(self._get_nets(), self.loss, traj, target, has_aux=True)
        metrics.update(mets)
        for i in range(self.num_scales):
            getattr(self, f'updater_{i}')()
        return metrics

    def loss(self, traj, target):
        full_values = self.value_bases(traj)
        consistency = self.consistency_targets(traj, full_values)
        current = {k: v[:-1] for k, v in traj.items()}
        total, bases, metrics = 0.0, [], {}
        for i, net in enumerate(self._get_nets()):
            dist = net(current)
            residual = dist.mean()
            anchor = sg(bases[-1]) if i else jnp.zeros_like(residual)
            bases.append(anchor + residual)
            residual_target = sg(target[i] - anchor)
            head_loss = -dist.log_prob(residual_target)
            if i:
                projected = sg(consistency[i] - consistency[i-1])
                valid = self.full_consistency_steps(traj)
                # Encode the scalar projection with the residual critic's two-hot distribution.
                aux = -dist.log_prob(projected.astype(jnp.float32))[:valid]
                padding = jnp.zeros_like(residual[valid:], dtype=jnp.float32)
                aux_full = jnp.concatenate((aux, padding), axis=0)
                head_loss += getattr(self.config, 'consistency_weight', 1.0) * aux_full
                metrics.update(jaxutils.tensorstats(aux, f'critic_consistency_loss_{i}'))
            slow_dist = getattr(self, f'slow_{i}')(current)
            if self.config.critic_slowreg == 'logprob':
                reg = -dist.log_prob(sg(slow_dist.mean()))
            elif self.config.critic_slowreg == 'xent':
                reg = -jnp.einsum('...i,...i->...', sg(slow_dist.probs), jnp.log(dist.probs))
            else:
                raise NotImplementedError(self.config.critic_slowreg)
            total += head_loss + self.config.loss_scales.slowreg * reg
        loss = (total * sg(current['weight'])).mean() * self.config.loss_scales.critic
        return loss.astype(jnp.float32), metrics

    def score(self, traj, actor=None, slow=False):
        rew = self.rewfn(traj)
        values = self.value_bases(traj, slow)
        networks = self._get_slows() if slow else self._get_nets()
        features = [net.features(traj)[:-1] for net in networks]
        attention = self.compute_attn_lambda(traj, features, values[:, :-1])
        discount = (1.0 - 1.0 / jnp.asarray(self.horizons))[:, None, None]
        disc = discount * traj['cont'][1:][None]
        interm = rew[None] + disc * values[:, 1:] * (1.0-self.config.return_lambda)
        def scan(carry, inputs):
            reward, factor = inputs
            val = reward + factor * self.config.return_lambda * carry
            return val, val
        _, rets = jax.lax.scan(scan, values[:, -1],
            (jnp.swapaxes(interm, 0, 1), jnp.swapaxes(disc, 0, 1)), reverse=True)
        return rew, jnp.swapaxes(rets, 0, 1), values[:, :-1], attention


class ImagActorCritic(nj.Module):
    def __init__(self, critics, scales, act_space, config, act_priors=None):
        critics = {k: v for k, v in critics.items() if scales[k]}
        for key, scale in scales.items():
            assert not scale or key in critics, key
        self.critics = {k: v for k, v in critics.items() if scales[k]}
        self.scales = scales
        self.act_space = act_space
        self.act_priors = act_priors or {}
        self.config = config
        
        self.horizons = get_log_spaced_horizons(n_scales=getattr(config, 'num_scales', 5))
        self.num_scales = len(self.horizons)
        
        if len(act_space) == 1 and list(act_space.values())[0].discrete:
            self.grad = config.actor_grad_disc
        elif len(act_space) == 1:
            self.grad = config.actor_grad_cont
        else:
            self.grad = "reinforce"
        dist1, dist2 = config.actor_dist_disc, config.actor_dist_cont
        shapes = {
            k: (*s.shape, int(s.high)) if s.discrete else s.shape
            for k, s in act_space.items()
        }
        dists = {k: dist1 if v.discrete else dist2 for k, v in act_space.items()}
        self.actor = nets.MLP(**config.actor, name="actor", shape=shapes, dist=dists)
        
        self.advnorms = {}
        for key in self.critics:
            # 仅为最终融合的 Advantage 注册一个全局的动量归一化模块
            advnorm = jaxutils.Moments(**config.retnorm, name=f"advnorm_{key}")
            setattr(self, f"advnorm_{key}", advnorm)
            self.advnorms[key] = advnorm
            
        self.opt = jaxutils.Optimizer(name="actor_opt", **config.actor_opt)

    def initial(self, batch_size):
        return {}

    def policy(self, state, carry, sample=True):
        dist = self.actor(sg(state), batchdims=1)
        if sample:
            action = {k: v.sample(seed=nj.rng()) for k, v in dist.items()}
        else:
            action = {k: v.mode() for k, v in dist.items()}
        return action, carry

    def train(self, imagine, start, context):
        def loss_fn(start):
            traj = imagine(self.policy, start, self.config.imag_horizon)
            loss_val, (traj_out, metrics) = self.loss(traj)
            return loss_val, (traj_out, metrics)

        modules = [self.actor]
        for critic in self.critics.values():
            modules.extend(critic.attention_modules())
        mets, (traj_out, metrics) = self.opt(modules, loss_fn, start, has_aux=True)
        metrics.update(mets)
        
        for key, critic in self.critics.items():
            mets = critic.train(traj_out, self.actor)
            metrics.update({f"{key}_critic_{k}": v for k, v in mets.items()})
        return traj_out, metrics

    def loss(self, traj):
        metrics = {}
        advs = []
        attention_objectives = []
        
        total = sum(self.scales[k] for k in self.critics)

        for key, critic in self.critics.items():
            rew, rets, bases, lambdas_attn = critic.score(traj, self.actor)
            
            full_values = critic.value_bases(traj)
            projected = critic.consistency_targets(traj, full_values)
            values_last = jnp.moveaxis(bases, 0, -1)
            targets_last = jnp.moveaxis(projected, 0, -1)
            valid = critic.full_consistency_steps(traj)
            error = sg(consistency_error(sg(values_last[:valid]), targets_last[:valid]))
            # Historical probe padding repeats the last complete-window score.
            padding = jnp.repeat(error[-1:], values_last.shape[0] - valid, axis=0)
            error = jnp.concatenate((error, padding), axis=0)
            attention_last = jnp.moveaxis(lambdas_attn, 0, -1)
            alphas = dual_gate(error, attention_last)
            fused_returns = fuse(jnp.moveaxis(rets, 0, -1), alphas)
            fused_baseline = fuse(values_last, sg(alphas))
            fused_raw_adv = fused_returns - fused_baseline
            # A forward-zero term trains attention even for REINFORCE actors.
            attention_objectives.append(fuse(sg(jnp.moveaxis(rets, 0, -1)), alphas))
            ev_metrics = {
                f'{key}_lambda_probe_mean': (1.0 / (1.0 + error)).mean(),
                f'{key}_lambda_attn_mean': attention_last.mean(),
                f'{key}_lambda_combined_mean': alphas.mean(),
            }
            for i in range(self.num_scales):
                ev_metrics[f'{key}_lambda_bottleneck_{i}_mean'] = alphas[..., i].mean()

            # Native Dreamer return statistics scale both return and baseline.
            # Keep the module name stable for existing parameter/checkpoint trees.
            retnorm = getattr(self, f"advnorm_{key}")
            offset, invscale = retnorm(fused_returns)
            normed_ret = (fused_returns - offset) / invscale
            normed_base = (fused_baseline - offset) / invscale
            fused_normed_adv = normed_ret - normed_base
            attention_objectives[-1] = attention_objectives[-1] / sg(invscale)
            
            advs.append(fused_normed_adv * self.scales[key] / total)
            
            metrics.update(jaxutils.tensorstats(rew, f"{key}_reward_raw"))
            metrics.update(jaxutils.tensorstats(fused_normed_adv, f"{key}_fused_normed_adv"))
            metrics[f"{key}_return_rate"] = (jnp.abs(rets[-1]) >= 0.5).mean()
            metrics.update(ev_metrics)

        # 结合多 Critic 优势
        adv = jnp.stack(advs).sum(0)
        
        # 计算 Actor 策略梯度
        policy = self.actor(sg(traj))
        logpi = {k: v.log_prob(sg(traj[k]))[:-1] for k, v in policy.items()}
        
        loss = {
            "backprop": -adv,
            "reinforce": -sum(logpi.values()) * sg(adv),
        }[self.grad]
        
        ent = {k: v.entropy()[:-1] for k, v in policy.items()}
        for act_key, fn in self.act_priors.items():
            pi = policy[act_key]
            if isinstance(pi, jaxutils.OneHotDist):
                pi = tfd.Categorical(pi.logits_parameter())
            ent[act_key] = -pi.kl_divergence(fn(sg(traj)))[:-1]
            
        total_ent = sum(ent.values())
        
        # 恢复原始 DreamerV3 固定熵结构
        if self.grad == 'reinforce':
            attn_objective = jnp.stack(attention_objectives).sum(0)
            loss -= attn_objective - sg(attn_objective)
        loss -= self.config.actent * total_ent
        loss *= sg(traj["weight"])[:-1]
        loss *= self.config.loss_scales.actor

        traj_out = traj.copy()
        metrics.update(self._metrics(traj_out, policy, logpi, ent, adv))
        
        return loss.mean(), (traj_out, metrics)

    def _metrics(self, traj, policy, logpi, ent, adv):
        metrics = {}
        for key, space in self.act_space.items():
            act = jnp.argmax(traj[key], -1) if space.discrete else traj[key]
            metrics.update(jaxutils.tensorstats(act.astype(jnp.float32), f"{key}_action"))
            rand = (ent[key] - policy[key].minent) / (
                policy[key].maxent - policy[key].minent
            )
            rand = rand.mean(range(2, len(rand.shape)))
            metrics.update(jaxutils.tensorstats(rand, f"{key}_policy_randomness"))
            metrics.update(jaxutils.tensorstats(ent[key], f"{key}_policy_entropy"))
            metrics.update(jaxutils.tensorstats(logpi[key], f"{key}_policy_logprob"))
        metrics.update(jaxutils.tensorstats(adv, "adv"))
        metrics["imag_weight_dist"] = jaxutils.subsample(traj["weight"])
        return metrics