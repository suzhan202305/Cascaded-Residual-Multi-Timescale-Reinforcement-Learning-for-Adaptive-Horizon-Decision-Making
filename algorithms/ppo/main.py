# MIT License
#
# Copyright (c) 2019 CleanRL developers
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

from temporal import finite_targets, consistency_error, dual_gate, fuse, normalize_fused_advantage
from horizon_attention import ScaleGateReadout
import os
import sys
import json
import math
import inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checkpointing import Checkpoint, StopRequest, cpu_tree, capture_rng, restore_rng, trim_csv
from evaluation_protocol import preserve_evaluation_state, append_csv
os.environ.setdefault('MUJOCO_GL', 'egl')
import random
import time
from dataclasses import dataclass, field
import gymnasium as gym
from gymnasium.wrappers import TimeLimit
import numpy as np
import torch
torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
import tyro
from typing import Optional
import torch.nn.functional as F
import csv
import shimmy
import humanoid_bench
import cv2
import collections

def get_log_spaced_gammas(gamma_min=0.5, gamma_max=0.99, n_scales=7):
    """
    基于有效视界 (Effective Horizon) 生成对数均匀分布的 gamma 列表
    """
    if n_scales == 1:
        return (round(float(gamma_max), 4),)

    # 1. 换算成有效视界 H
    H_min = 1.0 / (1.0 - gamma_min)
    H_max = 1.0 / (1.0 - gamma_max)
    
    # 2. 在对数空间中均匀生成 H 列表
    H_log_spaced = np.logspace(np.log10(H_min), np.log10(H_max), num=n_scales)
    
    # 3. 换算回 gamma
    gammas = 1.0 - 1.0 / H_log_spaced
    
    # 保留四位小数
    return tuple(np.round(gammas, 4).tolist())

def evaluate(
    agent: torch.nn.Module,
    envs: gym.vector.VectorEnv,
    device: torch.device,
    eval_episodes: int,
):
    print("---------------------------------------")
    print("Start Evaluation using TRAINING ENV (State Preserved)")
    
    agent.eval() # 切换到评估模式
    
    obs, _ = envs.reset()
    episodic_returns = []
    
    # 确保 obs 转换为 tensor
    obs = torch.Tensor(obs).to(device)

    while len(episodic_returns) < eval_episodes:
        with torch.no_grad():
            action = agent.get_action_and_value(obs)[0]

        next_obs, _, _, _, infos = envs.step(action.cpu().numpy())

        if "final_info" in infos:
            for info in infos["final_info"]:
                if info and "episode" in info:
                    raw_ret = info['episode']['r']
                    raw_len = info['episode']['l']
                    
                    ret = raw_ret.item() if isinstance(raw_ret, np.ndarray) else raw_ret
                    length = raw_len.item() if isinstance(raw_len, np.ndarray) else raw_len
                    
                    print(f"Eval Episode {len(episodic_returns)+1}: Return={ret:.2f}, Length={length}")
                    episodic_returns.append(ret)
        
        obs = torch.Tensor(next_obs).to(device)

    mean_return = np.mean(episodic_returns)
    std_return = np.std(episodic_returns)
    print(f"Evaluation finished. Mean: {mean_return:.2f} +/- {std_return:.2f}")
    print("---------------------------------------")
    agent.train() # 切回训练模式
    return episodic_returns

@dataclass
class Args:
    exp_name: str = "rhd_explorer_ppo"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    env_name: str = "h1hand-walk-v0"
    total_timesteps: int = 20000000
    learning_rate: float = 3e-4
    num_envs: int = 1
    num_steps: int = 2048
    anneal_lr: bool = True
    lr_anneal_timesteps: Optional[int] = None
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    ent_coef: float = 0.00
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    capture_video: bool = False
    test_model: bool = True
    eval_interval: int = 10000  # Frames; this entry uses action repeat 1.
    eval_episodes: int = 10
    
    # --- RHD Hyperparameters ---
    gamma_list: tuple = field(default_factory=lambda: get_log_spaced_gammas(gamma_min=0.5, gamma_max=0.99, n_scales=5))
    
    num_scales: Optional[int] = None

    # 隐藏层维度
    pixel_obs: bool = False
    consistency_horizon: int = 5
    consistency_weight: float = 1.0
    hidden_dim: int = 256
    curriculum_rho: float = 0.05       # EMA 平滑系数，滤除 batch 级方差抖动


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

# --- RHD Agent ---
class NatureCNN(nn.Module):
    def __init__(self, obs_shape, hidden_dim):
        super().__init__()
        c, h, w = obs_shape
        # 标准的 Nature CNN 结构
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(c, 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # 动态计算卷积层展平后的维度
        with torch.no_grad():
            n_flatten = self.cnn(torch.zeros(1, c, h, w)).shape[1]
        
        self.linear = nn.Sequential(
            layer_init(nn.Linear(n_flatten, hidden_dim)),
            nn.ReLU()
        )

    def forward(self, x):
        # x 传入时是 uint8 (0-255)，在这里除以 255.0 进行归一化转为 float
        x = x.float() / 255.0
        return self.linear(self.cnn(x))

# --- RHD Agent ---
class RHDAgent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        self.args = args
        
        # 此时的 shape 已经是 (C, H, W)
        obs_shape = envs.single_observation_space.shape
        act_dim = np.prod(envs.single_action_space.shape)

        # [修改]：将 MLP 替换为 CNN
        self.encoder = (NatureCNN(obs_shape, args.hidden_dim) if len(obs_shape) == 3 else
            nn.Sequential(layer_init(nn.Linear(int(np.prod(obs_shape)), args.hidden_dim)), nn.Tanh()))
        
        # v2 state actor: two Tanh layers; v3 image actor: independent NatureCNN.
        self.actor_encoder = (NatureCNN(obs_shape, args.hidden_dim) if len(obs_shape) == 3 else
            nn.Sequential(
                layer_init(nn.Linear(int(np.prod(obs_shape)), args.hidden_dim)), nn.Tanh(),
                layer_init(nn.Linear(args.hidden_dim, args.hidden_dim)), nn.Tanh()))

        self.num_scales = len(args.gamma_list)
        
        # --- 剩余的 Value Heads 和 Actor 输出层保持完全不变 ---
        self.value_heads = nn.ModuleList([
            nn.Sequential(
                layer_init(nn.Linear(args.hidden_dim, args.hidden_dim // 2)),
                nn.Tanh(),
                layer_init(nn.Linear(args.hidden_dim // 2, 1), std=1.0)
            )
            for _ in range(self.num_scales)
        ])

        self.register_buffer("adv_var", torch.ones(len(args.gamma_list), dtype=torch.float32))

        self.actor_mean = layer_init(nn.Linear(args.hidden_dim, act_dim), std=0.01)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

        active_mask = torch.zeros(self.num_scales, dtype=torch.bool)
        active_mask[0] = True
        self.register_buffer("active_mask", active_mask)

        # Keep the historical actor/critic initialization and sampling RNG unchanged.
        with torch.random.fork_rng(devices=[]):
            self.attn_query = nn.Linear(args.hidden_dim, args.hidden_dim)
            self.attn_tokens = nn.Linear(args.hidden_dim // 2 + 2, args.hidden_dim)
            self.horizon_attention = nn.MultiheadAttention(args.hidden_dim, 1, batch_first=True)
            self.attn_output = ScaleGateReadout(args.hidden_dim)

    def get_action_and_value(self, x, action=None):
        hidden = self.encoder(x)
        
        all_values = []
        residuals = [] 
        
        # 彻底统一的级联计算图
        for i in range(self.num_scales):
            out = self.value_heads[i](hidden)
            residuals.append(out)
            
            if i == 0:
                # 第 0 层的输出即为 V_0
                all_values.append(out)
            else:
                # 第 k 层的输出为 V_{k-1}.detach() + R_k
                v_curr = all_values[-1].detach() + out
                all_values.append(v_curr)
            
        all_values_tensor = torch.cat(all_values, dim=-1)
        residuals_tensor = torch.cat(residuals, dim=-1) # 现在维度是 [batch, num_scales]

        actor_hidden = self.actor_encoder(x)

        action_mean = self.actor_mean(actor_hidden)
        probs = Normal(action_mean, torch.exp(self.actor_logstd.expand_as(action_mean)))
        
        if action is None:
            action = probs.sample()
            
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), all_values_tensor, residuals_tensor

    def get_attn_lambda(self, x, values=None):
        hidden = self.encoder(x)
        features, reconstructed = [], []
        for i, head in enumerate(self.value_heads):
            h = head[:-1](hidden)
            residual = head[-1](h)
            features.append(h.detach())
            anchor = reconstructed[-1].detach() if i else torch.zeros_like(residual)
            reconstructed.append(anchor + residual)
        if values is None:
            values = torch.cat(reconstructed, dim=-1)
        gamma = torch.as_tensor(self.args.gamma_list, device=x.device, dtype=hidden.dtype)
        gamma = gamma[None, :, None].expand(hidden.shape[0], -1, -1)
        tokens = torch.cat((torch.stack(features, dim=1), values.detach()[..., None], gamma), dim=-1)
        tokens = self.attn_tokens(tokens)
        query = self.attn_query(hidden.detach())[:, None]
        context, _ = self.horizon_attention(query, tokens, tokens, need_weights=False)
        return self.attn_output(context[:, 0], tokens)



import gymnasium as gym
from gymnasium.wrappers import TimeLimit
import numpy as np

class PixelAndStackWrapper(gym.Wrapper):
    def __init__(self, env, img_size=(84, 84), num_stack=3):
        super().__init__(env)
        self.img_size = img_size
        self.num_stack = num_stack
        # 展平通道：RGB 3通道 * 堆叠帧数 (例如 3帧 = 9通道)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, 
            shape=(3 * num_stack, img_size[0], img_size[1]), 
            dtype=np.uint8
        )
        self.frames = collections.deque(maxlen=num_stack)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = self._get_frame()
        for _ in range(self.num_stack):
            self.frames.append(frame)
        return self._get_obs(), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self.frames.append(self._get_frame())
        return self._get_obs(), reward, term, trunc, info

    def _get_frame(self):
        # 获取最底层的环境实例
        base_env = self.env.unwrapped
        
        # 绕过 HumanoidBench 报错的 task.render()，直接调用最底层的 renderer
        # 强制传入 "rgb_array"，符合新版 gymnasium 的标准
        if hasattr(base_env, "mujoco_renderer"):
            img = base_env.mujoco_renderer.render("rgb_array")
        elif hasattr(base_env, "_env") and hasattr(base_env._env, "mujoco_renderer"):
            # 适配 HumanoidBench 的特定嵌套层级
            img = base_env._env.mujoco_renderer.render("rgb_array")
        else:
            # 最后的退路，如果前面的属性都不存在则调用默认 render
            img = self.env.render()

        # 缩放到 NatureCNN 适配的 84x84
        img = cv2.resize(img, self.img_size, interpolation=cv2.INTER_AREA)
        # MuJoCo 默认是 (H, W, C)，转为 PyTorch 需要的 (C, H, W)
        return np.transpose(img, (2, 0, 1))

    def _get_obs(self):
        # 将队列中的多帧在通道维度拼接: shape 变成 (9, 84, 84)
        return np.concatenate(list(self.frames), axis=0)

def transform_observation(env, transform):
    options = {}
    if "observation_space" in inspect.signature(gym.wrappers.TransformObservation).parameters:
        options["observation_space"] = env.observation_space
    return gym.wrappers.TransformObservation(env, transform, **options)


def observation_normalizers(envs):
    for env in envs.envs:
        while isinstance(env, gym.Wrapper):
            if isinstance(env, gym.wrappers.NormalizeObservation):
                yield env
                break
            env = env.env


def normalization_state(envs):
    return [dict(mean=w.obs_rms.mean.copy(), var=w.obs_rms.var.copy(),
                 count=float(w.obs_rms.count), epsilon=w.epsilon)
            for w in observation_normalizers(envs)]


def restore_normalization(envs, states):
    wrappers = list(observation_normalizers(envs))
    if len(wrappers) != len(states):
        raise ValueError("Checkpoint observation normalizers differ from this run")
    for wrapper, state in zip(wrappers, states):
        wrapper.obs_rms.mean = np.asarray(state["mean"]).copy()
        wrapper.obs_rms.var = np.asarray(state["var"]).copy()
        wrapper.obs_rms.count = state["count"]


def completed_episodes(infos):
    # Gym 0.29 uses a final_info object array; Gym 1.x uses a vectorized dict.
    final = infos.get("final_info", infos)
    if isinstance(final, dict):
        episode = final.get("episode")
        if episode is None:
            return []
        returns = np.atleast_1d(episode["r"])
        lengths = np.atleast_1d(episode["l"])
        mask = np.atleast_1d(final.get("_episode", np.ones(len(returns), dtype=bool)))
        return [(i, float(returns[i]), int(lengths[i])) for i in range(len(returns)) if mask[i]]
    result = []
    for i, info in enumerate(final):
        if info and "episode" in info:
            ep = info["episode"]
            result.append((i, float(np.asarray(ep["r"]).item()), int(np.asarray(ep["l"]).item())))
    return result


def make_env(env_name, idx, capture_video, run_name, pixel_obs=False, normalization=None):
    def thunk():
        # Original v3 image factory and v2 state factory.
        if pixel_obs or (capture_video and idx == 0):
            env = gym.make(env_name, render_mode="rgb_array")
        else:
            env = gym.make(env_name)
        if not pixel_obs and capture_video and idx == 0:
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        env = TimeLimit(env, max_episode_steps=1000)
        env = gym.wrappers.RecordEpisodeStatistics(env)

        if pixel_obs:
            env = PixelAndStackWrapper(env, img_size=(84, 84), num_stack=3)
            env = gym.wrappers.ClipAction(env)
        else:
            env = gym.wrappers.FlattenObservation(env)
            env = gym.wrappers.ClipAction(env)
            if normalization is None:
                env = gym.wrappers.NormalizeObservation(env)
            else:
                mean, var = normalization["mean"], normalization["var"]
                epsilon = normalization["epsilon"]
                env = transform_observation(env, lambda obs: (obs - mean) / np.sqrt(var + epsilon))
            env = transform_observation(env, lambda obs: np.clip(obs, -10, 10))

        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env
    return thunk

if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.eval_interval < 0 or args.eval_episodes < 1:
        raise ValueError("eval_interval must be nonnegative and eval_episodes positive")
    if args.num_scales is not None:
        if args.num_scales < 1:
            raise ValueError("num_scales must be positive")
        args.gamma_list = get_log_spaced_gammas(
            gamma_min=min(args.gamma_list), gamma_max=max(args.gamma_list),
            n_scales=args.num_scales)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    gammas_tensor = torch.tensor(args.gamma_list, device=device, dtype=torch.float32)
    lambdas_tensor = torch.ones_like(gammas_tensor) * args.gae_lambda

    run_name = f"{args.exp_name}_{args.env_name.split('/')[-1]}_{int(time.time())}"
    run_dir = os.environ.get("TPAMI_RUN_DIR", f"runs/{run_name}")
    
    # 确保当前 run 的专属文件夹存在
    os.makedirs(run_dir, exist_ok=True) 
    
    signature = {k:getattr(args,k) for k in [
        "env_name","seed","total_timesteps","num_envs","num_steps","gamma_list","consistency_horizon",
        "hidden_dim","pixel_obs","learning_rate","num_minibatches","update_epochs",
        "gae_lambda","clip_coef","ent_coef","vf_coef","max_grad_norm","norm_adv",
        "anneal_lr","consistency_weight"]}
    signature.update(method="v2_v3_original_ppo_with_paper_gates",
        critic_anchor="online_stop_gradient", adam_eps=1e-5, reward_clip=(-10.0, 10.0),
        gymnasium=gym.__version__, advantage="fixed_GAE_live_joint_gate", attention_objective="joint_ppo_surrogate",
        semantic_attention="context_scale_readout_v1")
    if args.lr_anneal_timesteps is not None:
        if args.lr_anneal_timesteps < 1:raise ValueError("lr_anneal_timesteps must be positive")
        signature["lr_anneal_timesteps"] = args.lr_anneal_timesteps
    signature["advantage_normalization"] = "minibatch_center_rollout_scale"
    signature["gamma_list"] = tuple(signature["gamma_list"])
    checkpoint = Checkpoint(run_dir, dict(algorithm="ppo",**signature))
    restored = checkpoint.load()
    if restored:trim_csv(Path(run_dir)/"train.csv",restored["global_step"],"global_step")
    writer = SummaryWriter(run_dir, purge_step=restored["global_step"]+1 if restored else None)
    (Path(run_dir)/"config.json").write_text(json.dumps(vars(args),indent=2,default=str))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_name, i, args.capture_video, run_name, args.pixel_obs)
         for i in range(args.num_envs)]
    )
    if restored:
        restore_normalization(envs, restored["normalization"])
    agent = RHDAgent(envs, args).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size

    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    
    values_tensor = torch.zeros((args.num_steps, args.num_envs, len(args.gamma_list))).to(device)
    deltas_tensor = torch.zeros((args.num_steps, args.num_envs, len(args.gamma_list))).to(device)

    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    num_updates = args.num_iterations
    anneal_updates = num_updates if args.lr_anneal_timesteps is None else max(1, args.lr_anneal_timesteps // args.batch_size)
    manual_ep_ret = np.zeros(args.num_envs)
    manual_ep_len = np.zeros(args.num_envs)

    from collections import deque
    recent_returns = deque(maxlen=100)
    recent_lengths = deque(maxlen=100)

    macro_window_size = max(20, int(num_updates * 0.01))
    macro_returns = deque(maxlen=macro_window_size)

    # =========================================================================
    # [修改] 初始化 CSV 记录器，保存在当前实验的专属文件夹中
    # =========================================================================
    csv_path = os.path.join(run_dir, "train.csv")  # <--- 指向 run_dir
    csv_exists = os.path.exists(csv_path) and os.path.getsize(csv_path)>0
    csv_file = open(csv_path, mode="a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:csv_writer.writerow(["global_step", "return", "length"]) # 写入表头
    print(f"CSV data will be dynamically saved to: {os.path.abspath(csv_path)}")
    # =========================================================================

    completed_update = 0
    if restored:
        agent.load_state_dict(restored["model"])
        optimizer.load_state_dict(restored["optimizer"])
        global_step = int(restored["global_step"])
        completed_update = int(restored["update"])
        recent_returns.extend(restored["recent_returns"])
        recent_lengths.extend(restored["recent_lengths"])
        restore_rng(restored["rng"])
    if restored:
        trim_csv(Path(run_dir)/"eval.csv", global_step, "global_step")
        trim_csv(Path(run_dir)/"eval_episodes.csv", global_step, "global_step")
    next_evaluation = ((global_step // args.eval_interval + 1) * args.eval_interval
                       if args.eval_interval else None)
    last_evaluation_step = None

    def evaluate_policy():
        with preserve_evaluation_state(agent, torch_rng=True):
            norm_states = normalization_state(envs)
            evaluation = make_env(args.env_name, 10000, False, run_name, args.pixel_obs,
                normalization=norm_states[0] if norm_states else None)()
            scores = []
            try:
                agent.eval()
                for episode in range(args.eval_episodes):
                    observation, _ = evaluation.reset(seed=args.seed+10000+episode)
                    score, length, done = 0.0, 0, False
                    while not done:
                        with torch.no_grad():
                            hidden = agent.actor_encoder(torch.as_tensor(
                                np.asarray(observation)[None], device=device, dtype=torch.float32))
                            action = agent.actor_mean(hidden)[0].cpu().numpy()
                        observation, reward, terminated, truncated, info = evaluation.step(action)
                        score += float(reward)
                        length += 1
                        done = terminated or truncated
                        if done:
                            records = completed_episodes(info)
                            if records:
                                score = records[0][1]
                    scores.append(dict(return_=score, length=length))
            finally:
                evaluation.close()
        result = dict(episodes=scores,
            mean_return=float(np.mean([x["return_"] for x in scores])),
            std_return=float(np.std([x["return_"] for x in scores])))
        append_csv(Path(run_dir)/"eval.csv", ["global_step", "return", "length", "frame"],
            [dict(global_step=global_step, frame=global_step, **{"return": result["mean_return"],
                "length": float(np.mean([x["length"] for x in scores]))})])
        append_csv(Path(run_dir)/"eval_episodes.csv",
            ["global_step", "eval_episode", "return", "length", "frame"],
            [dict(global_step=global_step, frame=global_step, eval_episode=i,
                **{"return": x["return_"], "length": x["length"]}) for i,x in enumerate(scores)])
        writer.add_scalar("eval/mean_return", result["mean_return"], global_step)
        writer.add_scalar("eval/std_return", result["std_return"], global_step)
        return result

    stop = StopRequest()
    def save_checkpoint():
        csv_file.flush()
        writer.flush()
        checkpoint.save(dict(model=cpu_tree(agent.state_dict()),
            optimizer=cpu_tree(optimizer.state_dict()),global_step=global_step,
            update=completed_update,recent_returns=list(recent_returns),
            recent_lengths=list(recent_lengths),normalization=normalization_state(envs),
            rng=capture_rng(True)),global_step)
    if not restored:save_checkpoint()

    for update in range(completed_update + 1, num_updates + 1):
        if stop.requested:break
        if args.anneal_lr:
            frac = max(0.0, 1.0 - (update - 1.0) / anneal_updates)
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        # --- 1. Rollout & Exploration ---
        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                # [修改] 提取 att_ws 并保存到 buffer 中，这对于后续融合 Advantage 极其关键
                action, logprob, _, all_vs, _ = agent.get_action_and_value(next_obs)
                values_tensor[step] = all_vs
                
            actions[step] = action
            logprobs[step] = logprob

            next_obs_numpy, reward, term, trunc, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(term, trunc)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            
            next_obs = torch.Tensor(next_obs_numpy).to(device)
            next_done = torch.Tensor(done).to(device)

            if args.pixel_obs:
                # v3 logs manually accumulated training rewards.
                manual_ep_ret += reward
                manual_ep_len += 1
                episodes = [(i, float(manual_ep_ret[i]), int(manual_ep_len[i]))
                            for i in range(args.num_envs) if done[i]]
                for i, _, _ in episodes:
                    manual_ep_ret[i] = 0
                    manual_ep_len[i] = 0
            else:
                # v2 logs raw episode statistics from before reward clipping.
                episodes = completed_episodes(infos)
            for _, ret, length in episodes:
                writer.add_scalar("charts/episodic_return", ret, global_step)
                writer.add_scalar("charts/episodic_length", length, global_step)
                csv_writer.writerow([global_step, ret, length])
                csv_file.flush()
                recent_returns.append(ret)
                recent_lengths.append(length)
            if next_evaluation is not None and global_step >= next_evaluation:
                evaluate_policy()
                last_evaluation_step = global_step
                next_evaluation = (global_step // args.eval_interval + 1) * args.eval_interval

        # --- 3. Dual GAE Computation (Advantage Fusion) ---
        b_returns_matrix = torch.zeros((args.num_steps, args.num_envs, len(args.gamma_list))).to(device)
        b_advantages_matrix = torch.zeros((args.num_steps, args.num_envs, len(args.gamma_list))).to(device)

        with torch.no_grad():
            _, _, _, next_all_vs, _ = agent.get_action_and_value(next_obs)

        gammas_view = gammas_tensor.view(1, 1, -1)
        lambdas_view = lambdas_tensor.view(1, 1, -1)
        decay_factors = gammas_view * lambdas_view

        gae = torch.zeros((args.num_envs, len(args.gamma_list))).to(device)

        for t in reversed(range(args.num_steps)):
            if t == args.num_steps - 1:
                nextnonterminal = 1.0 - next_done.unsqueeze(1)
                nextvalues = next_all_vs
            else:
                nextnonterminal = 1.0 - dones[t + 1].unsqueeze(1)
                nextvalues = values_tensor[t + 1]

            # 仅仅计算各个 Basis 的 GAE
            delta = rewards[t].unsqueeze(1) + gammas_view.squeeze(0) * nextvalues * nextnonterminal - values_tensor[t]
            deltas_tensor[t] = delta
            gae = delta + decay_factors.squeeze(0) * nextnonterminal * gae
            b_advantages_matrix[t] = gae
            b_returns_matrix[t] = gae + values_tensor[t]
            
        with torch.no_grad():
            full_values = torch.cat((values_tensor, next_all_vs[None]), dim=0)
            continuation = torch.cat((1.0-dones[1:], (1.0-next_done)[None]), dim=0)
            projected = finite_targets(full_values, rewards, gammas_tensor,
                args.consistency_horizon, continuation)
            probe_error = consistency_error(values_tensor, projected)
            snapshot_attn = agent.get_attn_lambda(obs.reshape((-1,) + envs.single_observation_space.shape),
                values_tensor.reshape(-1, len(args.gamma_list))).reshape_as(probe_error)
            alphas = dual_gate(probe_error, snapshot_attn)
            snapshot_adv = fuse(b_advantages_matrix, alphas)
            adv_scale = snapshot_adv.std() + 1e-8 if args.norm_adv else 1.0
        b_probe_flat = probe_error.reshape(-1, len(args.gamma_list))
        b_projected_flat = projected.reshape(-1, len(args.gamma_list))
        b_raw_adv_flat = b_advantages_matrix.reshape(-1, len(args.gamma_list))

        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_returns_flat = b_returns_matrix.reshape(-1, len(args.gamma_list))

        # --- 4. PPO Update ---
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                # 获取包含了网络直接输出的 residuals (R_k)
                _, newlogprob, entropy, new_all_vs, new_residuals = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])

                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                # -------------------------------------------------------------
                # [核心修正] A. 采用 S-CEVG 物理融合后的残差 Advantage
                # -------------------------------------------------------------
                # 直接从我们之前处理好的全局 fused_adv 展平张量中取数据
                # Rollout GAE/probe are fixed; learned gates and minibatch centering stay differentiable.
                attention = agent.get_attn_lambda(b_obs[mb_inds], new_all_vs)
                mb_alphas = dual_gate(b_probe_flat[mb_inds].detach(), attention)
                mb_fused_adv = normalize_fused_advantage(
                    fuse(b_raw_adv_flat[mb_inds].detach(), mb_alphas),
                    adv_scale, args.norm_adv)

                # A single PPO surrogate jointly updates the actor and attention.
                pg_loss1 = -mb_fused_adv * ratio
                pg_loss2 = -mb_fused_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # -------------------------------------------------------------
                # B. Value Loss (online stop-gradient residual anchors)
                # -------------------------------------------------------------
                mse_loss = 0
                consistency_loss = 0
                for i in range(len(args.gamma_list)):
                    target_Gk = b_returns_flat[mb_inds, i].detach()
                    
                    if i == 0:
                        # 第 0 层依然是基础目标
                        residual_target = target_Gk
                    else:
                        # Eq. 7: use the current online shorter-scale estimate as a stopped anchor.
                        v_prev_online = new_all_vs[:, i-1].detach()
                        residual_target = target_Gk - v_prev_online
                        
                    # 预测值：当前网络输出的残差项
                    pred_residual = new_residuals[:, i]
                    # Retain the historical PPO half-MSE convention for both terms.
                    mse_loss += 0.5 * ((pred_residual - residual_target) ** 2).mean()
                    if i > 0:
                        projection = (b_projected_flat[mb_inds, i] - b_projected_flat[mb_inds, i-1]).detach()
                        consistency_loss += 0.5 * ((pred_residual - projection) ** 2).mean()

                # =====================================================================
                # [探针代码]
                # =====================================================================
                if epoch == 0 and start == 0:

                    # 3. Residuals (残差) 探针
                    for idx, g in enumerate(args.gamma_list):
                        r_k = new_residuals[:, idx]
                        writer.add_scalar(f"Probe_C_Residuals/AbsMean_R{idx}_gamma_{g}", r_k.abs().mean().item(), global_step)
                        writer.add_scalar(f"Probe_C_Residuals/Var_R{idx}_gamma_{g}", r_k.var().item(), global_step)

                    writer.add_scalar("Probe_D_Loss_Scale/Basis_MSE_Loss", mse_loss.item(), global_step)
                    writer.add_scalar("Probe_D_Loss_Scale/Consistency_Aux_Loss", consistency_loss.item(), global_step)
                        
                    # [修改] 记录范德蒙德门控在这个 batch 内的平均开启程度
                    for idx, g in enumerate(args.gamma_list):
                        writer.add_scalar(f"Probe_E_Curriculum/Gate_alpha_{idx}_gamma_{g}", alphas[:, :, idx].mean().item(), global_step)

                    # 记录当前的平均开门总数 (Active Horizon Index)
                    writer.add_scalar("Probe_E_Curriculum/Active_Horizon_Index", alphas.sum(dim=2).mean().item(), global_step)

                
                # -----------------------------------------------------------
                # E. 聚合所有 Loss (重构为极简版)
                # -----------------------------------------------------------
                v_loss = mse_loss + args.consistency_weight * consistency_loss
                entropy_loss = entropy.mean()
                
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef


                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        completed_update = update
        if checkpoint.due(global_step) or stop.requested:
            save_checkpoint()
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        
        # --- 替换原本的 print("SPS:", ...) ---
        sps = int(global_step / (time.time() - start_time))
        if len(recent_returns) > 0:
            avg_ret = np.mean(recent_returns)
            avg_len = np.mean(recent_lengths)
            print(f"Update: {update:>4}/{num_updates} | Step: {global_step:>7} | SPS: {sps:>4} | Avg Return: {avg_ret:>6.2f} | Avg Length: {avg_len:>5.1f}")
        else:
            print(f"Update: {update:>4}/{num_updates} | Step: {global_step:>7} | SPS: {sps:>4}")

    save_checkpoint()
    if not stop.requested and args.test_model and completed_update>=num_updates:
        if last_evaluation_step == global_step:
            trim_csv(Path(run_dir)/"eval.csv", global_step-1, "global_step")
            trim_csv(Path(run_dir)/"eval_episodes.csv", global_step-1, "global_step")
        result = evaluate_policy()
        (Path(run_dir)/"FINAL_EVALUATION.json").write_text(json.dumps(result, indent=2))
    if not stop.requested:
        (Path(run_dir)/"FINISHED.json").write_text(json.dumps(dict(
            status="COMPLETE",steps=global_step,updates=completed_update),indent=2))
    stop.close()
    envs.close()
    writer.close()
    csv_file.close()

    # ====== [新增] 显式清理 EGL 渲染上下文 ======
    del envs  # 删除对象引用
    import gc
    gc.collect()  # 强制进行垃圾回收，触发所有 __del__
