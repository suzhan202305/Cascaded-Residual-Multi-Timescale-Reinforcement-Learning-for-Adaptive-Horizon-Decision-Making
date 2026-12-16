# Copyright 2021 Danijar Hafner
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
# of the Software, and to permit persons to whom the Software is furnished to do
# so, subject to the following conditions:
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

import importlib
import os
import pathlib
import sys
import warnings
from functools import partial as bind

import numpy as np

# def warn_with_traceback(
#       message, category, filename, lineno, file=None, line=None):
#   log = file if hasattr(file, 'write') else sys.stderr
#   import traceback
#   traceback.print_stack(file=log)
#   log.write(warnings.formatwarning(
#       message, category, filename, lineno, line))
# warnings.showwarning = warn_with_traceback

warnings.filterwarnings("ignore", ".*box bound precision lowered.*")
warnings.filterwarnings("ignore", ".*using stateful random seeds*")
warnings.filterwarnings("ignore", ".*is a deprecated alias for.*")
warnings.filterwarnings("ignore", ".*truncated to dtype int32.*")

directory = pathlib.Path(__file__).resolve()
directory = directory.parent
sys.path.append(str(directory.parent))
sys.path.append(str(directory.parent.parent))
sys.path.append(str(directory.parent.parent.parent))
__package__ = directory.name

import embodied
from embodied import wrappers


def main(argv=None):
    embodied.print(r"---  ___                           __   ______ ---")
    embodied.print(r"--- |   \ _ _ ___ __ _ _ __  ___ _ \ \ / /__ / ---")
    embodied.print(r"--- | |) | '_/ -_) _` | '  \/ -_) '/\ V / |_ \ ---")
    embodied.print(r"--- |___/|_| \___\__,_|_|_|_\___|_|  \_/ |___/ ---")

    from . import agent as agt

    parsed, other = embodied.Flags(configs=["defaults"]).parse_known(argv)
    config = embodied.Config(agt.Agent.configs["defaults"])
    for name in parsed.configs:
        config = config.update(agt.Agent.configs[name])
    config = embodied.Flags(config).parse(other)
    # A resumed run keeps the optimizer grouping recorded at training time.
    checkpoint = (embodied.Path(config.run.from_checkpoint) if config.run.from_checkpoint
                  else embodied.Path(config.logdir) / "checkpoint.ckpt")
    saved_config = checkpoint.parent / "config.yaml"
    if checkpoint.isfile() and saved_config.isfile():
        previous_mode = embodied.Config.load(saved_config).get("critic_clip_mode", "global")
        explicit_mode = any(arg.split("=", 1)[0] == "--critic_clip_mode" for arg in other)
        if explicit_mode and config.critic_clip_mode != previous_mode:
            raise ValueError(f"Checkpoint requires critic_clip_mode={previous_mode}")
        config = config.update({"critic_clip_mode": previous_mode})
    args = embodied.Config(
        **config.run,
        logdir=config.logdir,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
    )
    print("Run script:", args.script)

    logdir = embodied.Path(args.logdir)
    if args.script != "parallel_env":
        logdir.mkdirs()
        config.save(logdir / "config.yaml")

    embodied.timer.global_timer.enabled = args.timer

    if args.script == "train":
        embodied.run.train(
            bind(make_agent, config),
            bind(make_replay, config, "replay"),
            bind(make_env, config),
            bind(make_logger, config),
            args,
        )

    elif args.script == "train_eval":
        eval_config = config
        if "humanoid" in config.task:
            eval_config = eval_config.update({"env.humanoid.is_eval": True})
        elif config.task.startswith("carla_"):
            eval_config = eval_config.update({"env.carla.evaluation": True})
        embodied.run.train_eval(
            bind(make_agent, config),
            bind(make_replay, config, "replay"),
            bind(make_replay, config, "eval_replay", is_eval=True),
            bind(make_env, config),
            bind(make_env, eval_config, eval_env=True),
            bind(make_logger, config),
            args,
        )

    elif args.script == "train_holdout":
        assert config.eval_dir
        embodied.run.train_holdout(
            bind(make_agent, config),
            bind(make_replay, config, "replay"),
            bind(make_replay, config, config.eval_dir),
            bind(make_env, config),
            bind(make_logger, config),
            args,
        )

    elif args.script == "eval_only":
        embodied.run.eval_only(
            bind(make_agent, config),
            bind(make_env, config),
            bind(make_logger, config),
            args,
        )

    elif args.script == "parallel":
        embodied.run.parallel(
            bind(make_agent, config),
            bind(make_replay, config, "replay", rate_limit=True),
            bind(make_env, config),
            bind(make_logger, config),
            args,
        )

    elif args.script == "env":
        envid = args.env_replica
        if envid < 0:
            envid = int(os.environ["JOB_COMPLETION_INDEX"])
        embodied.run.parallel_env(bind(make_env, config), envid, args)

    else:
        raise NotImplementedError(args.script)


def make_agent(config):
    from . import agent as agt

    env = make_env(config, 0)
    agent = agt.Agent(env.obs_space, env.act_space, config)
    env.close()
    return agent


def make_logger(config):
    step = embodied.Counter()
    logdir = config.logdir
    multiplier = config.env.get(config.task.split("_")[0], {}).get("repeat", 1)
    outputs = [
        embodied.logger.TerminalOutput(config.filter, "Agent"),
        embodied.logger.JSONLOutput(logdir, "metrics.jsonl"),
        embodied.logger.JSONLOutput(logdir, "scores.jsonl", "episode/score"),
        # embodied.logger.TensorBoardOutput(
        #     logdir, config.run.log_video_fps, config.tensorboard_videos
        # ),
    ]
    logger = embodied.Logger(step, outputs, multiplier)
    return logger


def make_replay(config, directory=None, is_eval=False, rate_limit=False):
    directory = directory and embodied.Path(config.logdir) / directory
    size = config.replay_size // 10 if is_eval else config.replay_size
    kwargs = {}
    if rate_limit and config.run.train_ratio > 0:
        kwargs["samples_per_insert"] = config.run.train_ratio / config.batch_length
        kwargs["tolerance"] = 10 * config.batch_size
        kwargs["min_size"] = config.batch_size
    replay = embodied.replay.Replay(config.batch_length, size, directory, **kwargs)
    return replay


def make_env(config, index, *, eval_env=False, **overrides):
    suite, task = config.task.split("_", 1)
    if suite == "carla":
        from carla_runtime import CarlaEnv
        from embodied.envs.from_gymnasium import FromGymnasium

        if index != 0:
            raise ValueError("Use one environment per CARLA simulator.")
        env = CarlaEnv(config.task, seed=config.seed, channels_last=True,
                       evaluation=config.env.carla.evaluation)
        return wrap_env(FromGymnasium(env, obs_key="image", log_driving_distance=True), config)
    ctor = {
        "dmc": "embodied.envs.dmc:DMC",
        "humanoid": "embodied.envs.from_gymnasium:FromGymnasium",
    }[suite]
    if isinstance(ctor, str):
        module, cls = ctor.split(":")
        module = importlib.import_module(module)
        ctor = getattr(module, cls)
    kwargs = config.env.get(suite, {})
    kwargs.update(overrides)
    if suite == "dmc":
        kwargs.pop("use_seed", None)
        seed = np.random.SeedSequence([config.seed, index, int(eval_env)])
        kwargs.setdefault("seed", int(seed.generate_state(1)[0]))
    elif kwargs.get("use_seed", False):
        kwargs["seed"] = hash((config.seed, index))
    env = ctor(task, **kwargs)
    return wrap_env(env, config)


def wrap_env(env, config):
    args = config.wrapper
    for name, space in env.act_space.items():
        if name == "reset":
            continue
        elif not space.discrete:
            env = wrappers.NormalizeAction(env, name)
            if args.discretize:
                env = wrappers.DiscretizeAction(env, name, args.discretize)
    env = wrappers.ExpandScalars(env)
    if args.length:
        env = wrappers.TimeLimit(env, args.length, args.reset)
    if args.checks:
        env = wrappers.CheckSpaces(env)
    for name, space in env.act_space.items():
        if not space.discrete:
            env = wrappers.ClipAction(env, name)
    return env


if __name__ == "__main__":
    main()
