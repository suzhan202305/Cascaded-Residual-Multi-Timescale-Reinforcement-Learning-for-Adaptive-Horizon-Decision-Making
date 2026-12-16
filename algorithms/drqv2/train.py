# MIT License
#
# Copyright (c) Facebook, Inc. and its affiliates.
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

# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import warnings

warnings.filterwarnings('ignore', category=DeprecationWarning)

import os
import sys
import time
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpointing import Checkpoint, StopRequest, agent_state, load_agent_state, capture_rng, restore_rng, trim_csv, atomic_dump
from evaluation_protocol import evaluation_interval, isolated_evaluation, append_jsonl, trim_jsonl


import hydra
import numpy as np
import torch
from dm_env import specs

import dmc
import utils
from logger import Logger
from replay_buffer import ReplayBufferStorage, make_replay_loader

torch.backends.cudnn.benchmark = False 
torch.backends.cudnn.deterministic = True

def make_agent(obs_spec, action_spec, cfg):
    cfg.obs_shape = obs_spec.shape
    cfg.action_shape = action_spec.shape
    return hydra.utils.instantiate(cfg)


class Workspace:
    def __init__(self, cfg):
        self.work_dir = Path.cwd()
        print(f'workspace: {self.work_dir}')

        self.cfg = cfg
        if str(cfg.task_name).startswith("carla_"):
            if cfg.get("eval_every_steps") is None:
                cfg.eval_every_steps = evaluation_interval(cfg.task_name)
            self._eval_every_steps = int(cfg.eval_every_steps)
        else:
            if int(cfg.eval_every_frames) % int(cfg.action_repeat):
                raise ValueError("eval_every_frames must be divisible by action_repeat")
            self._eval_every_steps = int(cfg.eval_every_frames) // int(cfg.action_repeat)
        if self._eval_every_steps < 1 or int(cfg.num_eval_episodes) < 1:
            raise ValueError("Evaluation interval and episode count must be positive")
        self.cfg.save_snapshot = True
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)
        self.setup()

        obs_spec = self.train_env.observation_spec()
        action_spec = self.train_env.action_spec()

        self.agent = make_agent(obs_spec, action_spec, self.cfg.agent)
        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0
        signature = dict(algorithm="drqv2",
            task=str(cfg.task_name),seed=int(cfg.seed),target=str(cfg.agent._target_),
            gammas=list(cfg.agent.get("gammas",[])),horizon=int(cfg.agent.get("consistency_horizon",cfg.nstep)),
            nstep=int(cfg.nstep),batch_size=int(cfg.batch_size),
            replay_size=int(cfg.replay_buffer_size),action_repeat=int(cfg.action_repeat),
            frame_stack=int(cfg.frame_stack))
        implementation = getattr(self.agent, "implementation_tag", None)
        if implementation is not None:
            signature.update(
                implementation=implementation,
                attention_dim=int(self.agent.attention_dim),
                num_heads=4,
                shared_feature_grad=str(self.agent.shared_feature_grad),
                residual_head=str(self.agent.residual_head),
                consistency_weight=float(cfg.agent.get("consistency_weight", 1.0)))
        self._checkpoint = Checkpoint(self.work_dir, signature)

    def setup(self):
        # create logger
        self.logger = Logger(self.work_dir, use_tb=self.cfg.use_tb)
        # create envs
        cfg = self.cfg
        if cfg.task_name.startswith("carla_"):
            from carla_adapter import CarlaTimeSteps

            self.train_env = CarlaTimeSteps(cfg.task_name, cfg.seed)
            self.eval_env = CarlaTimeSteps(cfg.task_name, cfg.seed + 1, evaluation=True)
        else:
            self.train_env = dmc.make(cfg.task_name, cfg.frame_stack, cfg.action_repeat, cfg.seed)
            self.eval_env = dmc.make(cfg.task_name, cfg.frame_stack, cfg.action_repeat, cfg.seed)
        # create replay buffer
        data_specs = (self.train_env.observation_spec(),
                  self.train_env.action_spec(),
                  specs.Array((1,), np.float32, 'reward'),
                  specs.Array((1,), np.float32, 'discount'))

        self.replay_storage = ReplayBufferStorage(data_specs,
                                                  self.work_dir / 'buffer')

        self.replay_loader = make_replay_loader(
            self.work_dir / 'buffer', self.cfg.replay_buffer_size,
            self.cfg.batch_size, self.cfg.replay_buffer_num_workers,
            self.cfg.save_snapshot, self.cfg.nstep, self.cfg.discount)
        self._replay_iter = None


    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.action_repeat

    @property
    def replay_iter(self):
        if self._replay_iter is None:
            self._replay_iter = iter(self.replay_loader)
        return self._replay_iter

    @isolated_evaluation(torch_rng=True)
    def eval(self):
        step, episode, total_reward = 0, 0, 0
        rewards = []
        distances = []
        carla = self.cfg.task_name.startswith("carla_")
        eval_until_episode = utils.Until(self.cfg.num_eval_episodes)
        while eval_until_episode(episode):
            episode_reward, episode_length = 0, 0
            time_step = self.eval_env.reset()
            while not time_step.last():
                with torch.no_grad(), utils.eval_mode(self.agent):
                    action = self.agent.act(time_step.observation, self.global_step, eval_mode=True)
                time_step = self.eval_env.step(action)
                reward = time_step.reward
                if isinstance(reward, np.ndarray):
                    reward = reward.item()
                total_reward += reward
                episode_reward += reward
                step += 1
                episode_length += 1
            episode += 1
            rewards.append(episode_reward)
            record = dict(step=self.global_step, frame=self.global_frame,
                          eval_episode=episode-1, episode_reward=float(episode_reward),
                          episode_length=episode_length*self.cfg.action_repeat,
                          episode_steps=episode_length)
            if carla:
                record["driving_distance"] = float(self.eval_env.info["driving_distance"])
            append_jsonl(self.work_dir/"eval_episodes.jsonl", [record])
            if carla:
                distances.append(self.eval_env.info["driving_distance"])
        with self.logger.log_and_dump_ctx(self.global_frame, ty='eval') as log:
            log('episode_reward', total_reward / episode)
            log('std_reward', np.std(rewards))
            if distances:
                log('driving_distance', np.mean(distances))
            log('episode_length', step * self.cfg.action_repeat / episode)
            log('episode', self.global_episode)
            log('step', self.global_step)
        # =============================

    def train(self):
        # predicates
        train_until_step = utils.Until(self.cfg.num_train_frames,
                                       self.cfg.action_repeat)
        seed_until_step = utils.Until(self.cfg.num_seed_frames,
                                      self.cfg.action_repeat)
        eval_every_step = utils.Every(self._eval_every_steps)
        episode_step, episode_reward = 0, 0
        time_step = self.train_env.reset()
        self.replay_storage.add(time_step)
        metrics = None
        stop = StopRequest()
        while train_until_step(self.global_step) and not stop.requested:
            if time_step.last():
                self._global_episode += 1
                # wait until all the metrics schema is populated
                if metrics is not None:
                    # log stats
                    elapsed_time, total_time = self.timer.reset()
                    episode_frame = episode_step * self.cfg.action_repeat
                    with self.logger.log_and_dump_ctx(self.global_frame,
                                                      ty='train') as log:
                        log('fps', episode_frame / elapsed_time)
                        log('total_time', total_time)
                        log('episode_reward', episode_reward)
                        log('episode_length', episode_frame)
                        log('episode', self.global_episode)
                        log('buffer_size', len(self.replay_storage))
                        log('step', self.global_step)

                # reset env
                time_step = self.train_env.reset()
                self.replay_storage.add(time_step)
                # try to save snapshot
                if self.cfg.save_snapshot:
                    self.save_snapshot()
                episode_step = 0
                episode_reward = 0

            # try to evaluate
            if eval_every_step(self.global_step):
                self.logger.log('eval_total_time', self.timer.total_time(),
                                self.global_frame)
                self.eval()

            # sample action
            with torch.no_grad(), utils.eval_mode(self.agent):
                action = self.agent.act(time_step.observation,
                                        self.global_step,
                                        eval_mode=False)

            # try to update the agent
            if not seed_until_step(self.global_step):
                metrics = self.agent.update(self.replay_iter, self.global_step)
                self.logger.log_metrics(metrics, self.global_frame, ty='train')

            # take env step
            time_step = self.train_env.step(action)
            reward = time_step.reward.item() if isinstance(time_step.reward, np.ndarray) else time_step.reward
            episode_reward += reward
            self.replay_storage.add(time_step)
            episode_step += 1
            self._global_step += 1
            if self._checkpoint.due(self.global_step):
                self.save_snapshot()

        completed = not stop.requested and self.global_frame >= self.cfg.num_train_frames
        if completed and self.cfg.get('final_eval', True):
            self.eval()
        self.save_snapshot()
        if completed:
            atomic_dump(self.work_dir / 'FINISHED.json', dict(
                status='COMPLETE', frames=self.global_frame, agent_steps=self.global_step,
                evaluation_reward_units='original'), kind='json')
        self.train_env.close()
        self.eval_env.close()
        stop.close()

    def save_snapshot(self):
        self._checkpoint.save(dict(agent=agent_state(self.agent),
            step=self._global_step,episode=self._global_episode,
            elapsed=self.timer.total_time(),rng=capture_rng(True),
            replay_directory="buffer"),self._global_step)

    def load_snapshot(self):
        state=self._checkpoint.load()
        if state is None:
            self.save_snapshot()
            return False
        load_agent_state(self.agent,state["agent"])
        self._global_step=int(state["step"])
        self._global_episode=int(state["episode"])
        self.timer._start_time=time.time()-state["elapsed"]
        self.timer._last_time=time.time()
        for name in ["train.csv","eval.csv"]:
            trim_csv(self.work_dir/name,self.global_frame,key="frame")
        trim_jsonl(self.work_dir/"eval_episodes.jsonl", self.global_step)
        restore_rng(state["rng"])
        return True


@hydra.main(config_path='cfgs', config_name='config')
def main(cfg):
    from train import Workspace as W
    root_dir = Path.cwd()
    workspace = W(cfg)
    workspace.load_snapshot()
    workspace.train()


if __name__ == '__main__':
    main()
