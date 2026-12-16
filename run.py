"""Launch one of the five cascaded residual methods."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ("ppo", "sac", "drqv2", "dreamerv3", "tdmpc2")
DEFAULT_SAC_TASK = "dm_control/cheetah-run-v0"
DEFAULT_SAC_STEPS = 500_000


def command_for(args, run_dir, extra):
    base = ROOT / "algorithms" / args.algorithm
    cmd = [sys.executable]
    interval = args.eval_interval or (5000 if args.task.startswith("carla_") else 10000)
    if args.algorithm == "ppo":
        cmd += [str(base / "main.py"), "--env-name", args.task, "--seed", str(args.seed)]
        if args.task.startswith("dm_control/") and not {"--pixel-obs", "--no-pixel-obs"}.intersection(extra):
            cmd += ["--pixel-obs"]
        options = {"--total-timesteps": args.steps, "--num-scales": args.n, "--consistency-horizon": args.h}
        for flag, value in options.items():
            if value is not None:
                cmd += [flag, str(value)]
    elif args.algorithm == "sac":
        cmd += [str(base / "examples/mujoco/run_mujoco_sac.py"), f"--env_name={args.task}",
                f"--seed={args.seed}", f"--save_dir={run_dir}"]
        if args.steps is not None:
            cmd += [f"--max_steps={args.steps}"]
    elif args.algorithm == "drqv2":
        cmd += [str(base / "train.py"), f"task@_global_={args.task}", f"seed={args.seed}",
                f"hydra.run.dir={run_dir}"]
        if args.steps is not None:
            cmd += [f"num_train_frames={args.steps}"]
    elif args.algorithm == "dreamerv3":
        profiles = ["defaults"]
        if args.task.startswith(("dmc_", "carla_")):
            profiles.append("dmc_vision")
        if args.task.startswith("carla_"):
            profiles.append("carla")
        if args.task.startswith("humanoid_"):
            profiles.append("humanoid_benchmark")
        cmd += [str(base / "embodied/agents/dreamerv3/train.py"), "--configs", *profiles,
                f"--task={args.task}", f"--seed={args.seed}", f"--logdir={run_dir}"]
        if args.steps is not None:
            cmd += [f"--run.steps={args.steps}"]
    else:
        obs = "state" if args.task.startswith("humanoid_") else "rgb"
        cmd += [str(base / "tdmpc2/train.py"), "hydra/launcher=basic", "hydra.job.chdir=false",
                f"hydra.run.dir={run_dir}", f"task={args.task}", f"seed={args.seed}", "model_size=5", f"obs={obs}"]
        for key, value in {"steps": args.steps, "num_scales": args.n, "consistency_horizon": args.h}.items():
            if value is not None:
                cmd += [f"{key}={value}"]
    if args.algorithm == "ppo":
        cmd += ["--eval-interval", str(interval), "--eval-episodes", str(args.eval_episodes)]
    elif args.algorithm == "sac":
        cmd += [f"--eval_interval={interval}", f"--eval_episodes={args.eval_episodes}"]
    elif args.algorithm == "drqv2":
        key = "eval_every_steps" if args.task.startswith("carla_") else "eval_every_frames"
        cmd += [f"{key}={interval}", f"num_eval_episodes={args.eval_episodes}"]
    elif args.algorithm == "dreamerv3":
        cmd += ["--run.script=train_eval", f"--run.eval_every={interval}",
                f"--run.eval_eps={args.eval_episodes}"]
    else:
        cmd += [f"eval_freq={interval}", f"eval_episodes={args.eval_episodes}"]
    return cmd + extra, [str(base), str(ROOT / "algorithms")]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("CARLA 0.9.6 tasks: carla_highway and carla_ghost_pedestrian. "
                "CARLA_PORT and CARLA_EVAL_PORT select separate local simulators for training and evaluation. "
                "Set CARLA_PYTHON to the interpreter with the CARLA client installed."),
    )
    parser.add_argument("algorithm", nargs="?", choices=METHODS, default="sac")
    parser.add_argument("--method", choices=("ours",), default="ours")
    parser.add_argument("--task", help="Environment identifier. SAC defaults to DMControl Cheetah Run.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--n", type=int)
    parser.add_argument("--h", type=int)
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--checkpoint-every", type=int, default=10000)
    parser.add_argument("--eval-interval", type=int,
                        help="Evaluation interval: HB/DMC 10000 frames; CARLA 5000 decision steps.")
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    argv = sys.argv[1:]
    if "--" in argv:
        split = argv.index("--")
        args, extra = parser.parse_known_args(argv[:split])
        extra.extend(argv[split + 1:])
    else:
        args, extra = parser.parse_known_args(argv)
    if args.list:
        print("\n".join(METHODS))
        return
    if args.task is None:
        if args.algorithm != "sac":
            parser.error("--task is required for the selected algorithm")
        args.task = DEFAULT_SAC_TASK
    if args.algorithm == "sac" and args.task == DEFAULT_SAC_TASK and args.steps is None:
        args.steps = DEFAULT_SAC_STEPS
    if args.task.startswith("carla_"):
        if args.task not in ("carla_highway", "carla_ghost_pedestrian"):
            parser.error("choose carla_highway or carla_ghost_pedestrian")
        if args.algorithm == "ppo":
            parser.error("CARLA is available for SAC, DrQ-v2, DreamerV3, and TD-MPC2")
    for key, value in (("steps", args.steps), ("n", args.n), ("h", args.h),
                       ("checkpoint-every", args.checkpoint_every),
                       ("eval-interval", args.eval_interval), ("eval-episodes", args.eval_episodes)):
        if value is not None and value < 1:
            parser.error(f"--{key} must be positive")
    if (args.n is not None or args.h is not None) and args.algorithm not in ("ppo", "tdmpc2"):
        parser.error("--n and --h are supported by PPO and TD-MPC2")
    label = "".join(c if c.isalnum() or c in "-_." else "_" for c in args.task)
    if label in ("", ".", ".."):
        parser.error("invalid task name")
    run_name = f"seed{args.seed}"
    if args.n is not None or args.h is not None:
        run_name += f"_n{args.n or 'default'}_H{args.h or 'default'}"
    run_dir = args.run_dir or ROOT / "runs" / args.algorithm / label / run_name
    run_dir = run_dir.expanduser().resolve()
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd, paths = command_for(args, run_dir, extra)
    if args.dry_run:
        print(json.dumps({"cwd": str(run_dir), "command": cmd}, indent=2))
        return
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), TPAMI_RUN_DIR=str(run_dir),
               TPAMI_RESUME=args.resume, TPAMI_CHECKPOINT_EVERY=str(args.checkpoint_every))
    env.setdefault("MUJOCO_GL", "egl")
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".training.lock").open("a+") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proc = subprocess.Popen(cmd, cwd=run_dir, env=env, pass_fds=(lock.fileno(),) if os.name == "posix" else ())
        def forward(sig, frame):
            if proc.poll() is None:
                proc.send_signal(sig)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, forward)
        raise SystemExit(proc.wait())


if __name__ == "__main__":
    main()
