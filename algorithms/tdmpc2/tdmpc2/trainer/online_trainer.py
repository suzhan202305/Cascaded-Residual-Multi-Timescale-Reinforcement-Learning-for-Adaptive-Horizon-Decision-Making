import os
from pathlib import Path
from checkpointing import Checkpoint, StopRequest, agent_state, load_agent_state, capture_rng, restore_rng, trim_csv, atomic_dump
from time import time
from copy import deepcopy
from evaluation_protocol import evaluation_interval, isolated_evaluation, append_jsonl, trim_jsonl

import numpy as np
import torch
from tensordict.tensordict import TensorDict

from tdmpc2.trainer.base import Trainer


class OnlineTrainer(Trainer):
    """Trainer class for single-task online TD-MPC2 training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step = 0
        self._ep_idx = 0
        self._start_time = time()
        self._updates = 0
        if self.cfg.get("eval_freq") is None:
            self.cfg.eval_freq = evaluation_interval(self.cfg.task)
        if int(self.cfg.eval_freq) < 1 or int(self.cfg.eval_episodes) < 1:
            raise ValueError("Evaluation interval and episode count must be positive")
        self._frame_repeat = (4 if str(self.cfg.task).startswith("carla_") else
                              1 if str(self.cfg.task).startswith("humanoid_") else 2)
        interval_repeat = 1 if str(self.cfg.task).startswith("carla_") else self._frame_repeat
        if int(self.cfg.eval_freq) % interval_repeat:
            raise ValueError("Evaluation interval must represent whole decisions")
        self._eval_every_steps = int(self.cfg.eval_freq) // interval_repeat
        self._eval_env = None
        method = str(self.cfg.get("agent_variant", "ours"))
        consistency_horizon = int(self.cfg.get("consistency_horizon", 1))
        signature = dict(algorithm="tdmpc2", task=str(self.cfg.task),
            seed=int(self.cfg.seed), method=method,
            num_scales=int(self.cfg.get("num_scales",1)),
            consistency_horizon=consistency_horizon,
            horizon=int(self.cfg.horizon), batch_size=int(self.cfg.batch_size),
            model_size=int(self.cfg.model_size), obs=str(self.cfg.obs))
        signature["terminal_bootstrap"] = "humanoidbench_unmasked_v1"
        if method in ("ours", "paper"):
            signature["semantic_attention"] = "context_scale_readout_v1"
            if hasattr(self.buffer, "sampling_semantics"):
                signature["replay_sampling"] = self.buffer.sampling_semantics
                signature["attention_heads"] = int(self.cfg.get("attention_heads", self.cfg.get("num_heads", 1)))
            signature.update(train_horizon=int(self.cfg.horizon), replay_transitions=int(self.buffer.cfg.horizon),
                consistency_trajectory="replay_actions", critic_layout=self.agent.model.critic_layout,
                critic_shared_gradients="all_scales",
                critic_consistency_aggregation="per_member_native_ce_common_projection",
                critic_consistency_weight=float(self.cfg.get("consistency_weight", 1.0)))
            if self.agent.consistency_tail_uses_target:
                signature["critic_consistency_tail"] = "target_q"
        signature["critic_consistency_positions"] = "root"
        self._checkpoint = Checkpoint(self.cfg.work_dir, signature)
        state = self._checkpoint.load()
        self._resumed = state is not None
        if state:
            load_agent_state(self.agent, state["agent"])
            self.buffer.load_state_dict(state["buffer"])
            self._step = int(state["step"])
            self._ep_idx = int(state["episode"])
            self._updates = int(state["updates"])
            self._start_time = time() - state["elapsed"]
            if state.get("partial_episode"):
                self._ep_idx = self.buffer.add(torch.cat(state["partial_episode"]))
            for file in ["eval.csv","train_metrics_log.csv"]:
                trim_csv(Path(self.cfg.work_dir)/file,self._step)
            trim_jsonl(Path(self.cfg.work_dir)/"eval_episodes.jsonl", self._step)
            trim_jsonl(Path(self.cfg.work_dir)/"eval_summary.jsonl", self._step)
            if (Path(self.cfg.work_dir)/"eval.csv").exists():
                self.logger._eval = np.genfromtxt(Path(self.cfg.work_dir)/"eval.csv",
                    delimiter=",",skip_header=1,ndmin=2).tolist()
            restore_rng(state["rng"])

    def save_checkpoint(self):
        self._checkpoint.save(dict(agent=agent_state(self.agent),
            buffer=self.buffer.state_dict(), step=self._step, episode=self._ep_idx,
            updates=self._updates, elapsed=time()-self._start_time,
            partial_episode=getattr(self,"_tds",None), rng=capture_rng(True)),self._step)

    def common_metrics(self):
        """Return a dictionary of current metrics."""
        return dict(
            step=self._step,
            episode=self._ep_idx,
            total_time=time() - self._start_time,
        )

    @isolated_evaluation(torch_rng=True)
    def eval(self):
        """Evaluate a TD-MPC2 agent."""
        if self._eval_env is None:
            from tdmpc2.envs import make_env
            cfg = deepcopy(self.cfg)
            cfg.seed = int(cfg.seed) + 10000
            self._eval_env = make_env(cfg, evaluation=True)
        env = self._eval_env
        ep_rewards, ep_successes, ep_distances = [], [], []
        for i in range(self.cfg.eval_episodes):
            obs, done, ep_reward, t = env.reset()[0], False, 0, 0
            if self.cfg.save_video:
                self.logger.video.init(env, enabled=(i == 0))
            while not done:
                action = self.agent.act(obs, t0=t == 0, eval_mode=True)
                obs, reward, done, truncated, info = env.step(action)
                done = done or truncated
                ep_reward += reward
                t += 1
                if self.cfg.save_video:
                    self.logger.video.record(env)
            ep_rewards.append(ep_reward)
            ep_successes.append(info["success"])
            record = dict(step=self._step, frame=self._step*self._frame_repeat, eval_episode=i, episode_reward=float(ep_reward),
                          episode_length=t, episode_success=float(info["success"]),
                          success_subtasks=float(info.get("success_subtasks", 0)))
            if "driving_distance" in info:
                record["driving_distance"] = float(info["driving_distance"])
            append_jsonl(Path(self.cfg.work_dir)/"eval_episodes.jsonl", [record])
            if "driving_distance" in info:
                ep_distances.append(info["driving_distance"])
            if self.cfg.save_video:
                # self.logger.video.save(self._step)
                self.logger.video.save(self._step, key='results/video')
        metrics = dict(
            episode_reward=np.nanmean(ep_rewards),
            episode_reward_std=np.nanstd(ep_rewards),
            episode_rewards=[float(x) for x in ep_rewards],
            episode_success=np.nanmean(ep_successes),
        )
        if ep_distances:
            metrics["driving_distance"] = np.mean(ep_distances)
        append_jsonl(Path(self.cfg.work_dir)/"eval_summary.jsonl",
                     [dict(step=self._step, frame=self._step*self._frame_repeat, **metrics)])
        return metrics

    def to_td(self, obs, action=None, reward=None, terminated=False):
        """Creates a TensorDict for a new episode."""
        if isinstance(obs, dict):
            obs = TensorDict(obs, batch_size=(), device="cpu")
        else:
            obs = obs.unsqueeze(0).cpu()
        if action is None:
            action = torch.full_like(self.env.rand_act(), float("nan"))
        if reward is None:
            reward = torch.tensor(float("nan"))
        td = TensorDict(
            dict(
                obs=obs,
                action=action.unsqueeze(0),
                reward=reward.unsqueeze(0),
            ),
            batch_size=(1,),
        )
        td["terminated"] = torch.tensor([bool(terminated)], dtype=torch.bool)
        return td

    def train(self):
        """Train a TD-MPC2 agent."""
        train_metrics, done = {}, True
        stop = StopRequest()
        
        # ==========================================
        # 终极诊断 CSV 记录器初始化
        # ==========================================
        self.reward_log_path = os.path.join(self.cfg.work_dir, "train_metrics_log.csv")
        # 包含你需要诊断失败的所有核心变量
        if not os.path.exists(self.reward_log_path) or os.path.getsize(self.reward_log_path)==0:
          with open(self.reward_log_path, "w") as f:
              f.write("step,episode_reward,system_uncertainty,entropy,raw_q_mag,pi_scale,grad_norm,pi_loss,value_loss,consistency_loss,reward_loss,total_loss\n")
        print(f"全链路诊断指标将实时保存在: {self.reward_log_path}")
        # ==========================================

        if not self._resumed:
            self.save_checkpoint()
        while self._step <= self.cfg.steps and not stop.requested:
            if self._step == self.cfg.seed_steps:
                self.save_checkpoint()
            # Evaluate agent periodically
            if self._step % self._eval_every_steps == 0:
                eval_metrics = self.eval()
                eval_metrics.update(self.common_metrics())
                self.logger.log(eval_metrics, "eval")

            # Reset environment
            if done:
                if self._step > 0 and hasattr(self, '_tds'):
                    ep_reward = torch.tensor([td["reward"] for td in self._tds[1:]]).sum()
                    
                    # ==========================================
                    # 安全提取所有诊断变量 (如果网络还没开始更新，默认存入 NaN)
                    # ==========================================
                    uncert = train_metrics.get("system_uncertainty", float('nan'))
                    ent = train_metrics.get("entropy", float('nan'))
                    q_mag = train_metrics.get("raw_q_mag", float('nan'))
                    pi_sc = train_metrics.get("pi_scale", float('nan'))
                    gnorm = train_metrics.get("grad_norm", float('nan'))
                    p_loss = train_metrics.get("pi_loss", float('nan'))
                    v_loss = train_metrics.get("value_loss", float('nan'))
                    c_loss = train_metrics.get("consistency_loss", float('nan'))
                    r_loss = train_metrics.get("reward_loss", float('nan'))
                    t_loss = train_metrics.get("total_loss", float('nan'))

                    # 追加写入 CSV 文件
                    with open(self.reward_log_path, "a") as f:
                        f.write(f"{self._step},{ep_reward.item():.4f},{uncert:.4f},{ent:.4f},{q_mag:.4f},{pi_sc:.4f},{gnorm:.4f},{p_loss:.4f},{v_loss:.4f},{c_loss:.4f},{r_loss:.4f},{t_loss:.4f}\n")
                    # ==========================================

                    train_metrics.update(
                        episode_reward=ep_reward,
                        episode_success=info["success"],
                    )
                    train_metrics.update(self.common_metrics())

                    results_metrics = {'return': train_metrics['episode_reward'],
                                       'episode_length': len(self._tds[1:]),
                                       'success': train_metrics['episode_success'],
                                       'success_subtasks': info['success_subtasks'],
                                       'step': self._step,}
                
                    self.logger.log(train_metrics, "train")
                    self.logger.log(results_metrics, "results")
                    self._ep_idx = self.buffer.add(torch.cat(self._tds))

                obs = self.env.reset()[0]
                self._tds = [self.to_td(obs)]

            # Collect experience
            if self._step > self.cfg.seed_steps:
                action = self.agent.act(obs, t0=len(self._tds) == 1)
            else:
                action = self.env.rand_act()
            obs, reward, done, truncated, info = self.env.step(action)
            terminated = bool(done)
            done = done or truncated
            self._tds.append(self.to_td(obs, action, reward, terminated=terminated))

            # Update agent
            if self._step >= self.cfg.seed_steps:
                if self._step == self.cfg.seed_steps:
                    num_updates = self.cfg.seed_steps
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = 1
                pretrain_started = time()
                for update_index in range(num_updates):
                    _train_metrics = self.agent.update(self.buffer)
                    self._updates += 1
                    if num_updates > 1 and ((update_index + 1) % 100 == 0 or update_index + 1 == num_updates):
                        progress = dict(env_step=self._step, completed=update_index + 1,
                            total=num_updates, total_updates=self._updates,
                            seconds=time() - pretrain_started,
                            metrics={k: float(v) for k, v in _train_metrics.items()})
                        atomic_dump(Path(self.cfg.work_dir)/"pretrain_progress.json", progress, kind="json")
                        print(f"Seed pretraining: {update_index + 1}/{num_updates} updates", flush=True)
                train_metrics.update(_train_metrics)

            self._step += 1
            if self._step == self.cfg.seed_steps + 1 or self._checkpoint.due(self._step):
                self.save_checkpoint()

        self.save_checkpoint()
        stop.close()
        self.logger.finish(self.agent)