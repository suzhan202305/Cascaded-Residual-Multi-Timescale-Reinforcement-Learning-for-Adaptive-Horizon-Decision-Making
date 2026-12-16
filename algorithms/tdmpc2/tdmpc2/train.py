# MIT License
#
# Copyright (c) Nicklas Hansen (2023).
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

import os
import sys
import json
import time
from omegaconf import OmegaConf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if sys.platform != "darwin":
    os.environ.setdefault("MUJOCO_GL", "egl")

os.environ["LAZY_LEGACY_OP"] = "0"
import warnings

warnings.filterwarnings("ignore")
import torch

import hydra
from termcolor import colored

from tdmpc2.common.parser import parse_cfg
from tdmpc2.common.seed import set_seed
from tdmpc2.envs import make_env
from tdmpc2.paper_entry import create_agent, create_buffer
from tdmpc2.trainer.offline_trainer import OfflineTrainer
from tdmpc2.trainer.online_trainer import OnlineTrainer
from tdmpc2.common.logger import Logger

torch.backends.cudnn.benchmark = True


@hydra.main(config_name="config", config_path=".")
def train(cfg: dict):
    """
    Script for training single-task / multi-task TD-MPC2 agents.

    Most relevant args:
            `task`: task name (or mt30/mt80 for multi-task training)
            `model_size`: model size, must be one of `[1, 5, 19, 48, 317]` (default: 5)
            `steps`: number of training/environment steps (default: 10M)
            `seed`: random seed (default: 1)

    See config.yaml for a full list of args.

    Example usage:
    ```
            $ python train.py task=mt80 model_size=48
            $ python train.py task=mt30 model_size=317
            $ python train.py task=dog-run steps=7000000
    ```
    """
    # assert torch.cuda.is_available()
    assert cfg.steps > 0, "Must train for at least 1 step."
    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)
    print(colored("Work dir:", "yellow", attrs=["bold"]), cfg.work_dir)

    trainer_cls = OfflineTrainer if cfg.multitask else OnlineTrainer
    trainer = trainer_cls(
        cfg=cfg,
        env=make_env(cfg),
        agent=create_agent(cfg),
        buffer=create_buffer(cfg),
        logger=Logger(cfg),
    )
    Path(cfg.work_dir).mkdir(parents=True,exist_ok=True)
    OmegaConf.save(cfg,Path(cfg.work_dir)/"config.yaml")
    started=time.monotonic()
    trainer.train()
    training_seconds=time.monotonic()-started
    if not cfg.multitask and trainer._step>=cfg.steps:
        cfg.eval_episodes=10
        evaluation=trainer.eval()
        def simple(value):
            if isinstance(value,dict):return {k:simple(v)for k,v in value.items()}
            if isinstance(value,list):return [simple(v)for v in value]
            return value.item()if hasattr(value,"item")else value
        (Path(cfg.work_dir)/"FINAL_EVALUATION.json").write_text(json.dumps(
            dict(episodes=10,**simple(evaluation)),indent=2))
        windows = dict(
            real_training_horizon=trainer.buffer.cfg.horizon,
            planning_horizon=cfg.horizon,
        )
        if cfg.get("agent_variant", "ours") in ("ours", "paper"):
            windows.update(
                real_training_horizon=int(cfg.horizon),
                replay_transitions=int(trainer.buffer.cfg.horizon),
                consistency_horizon=int(cfg.consistency_horizon),
            )
        (Path(cfg.work_dir)/"FINISHED.json").write_text(json.dumps(dict(
            status="COMPLETE",steps=trainer._step,updates=trainer._updates,
            training_seconds=training_seconds,**windows),indent=2))
    print("\nTraining loop exited; latest checkpoint saved")


if __name__ == "__main__":
    train()
