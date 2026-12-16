import re
import os
from checkpointing import StopRequest, capture_rng, restore_rng
from evaluation_protocol import preserve_evaluation_state, append_jsonl, trim_jsonl
from collections import defaultdict
from functools import partial as bind

import embodied
import numpy as np


def train_eval(
    make_agent,
    make_train_replay,
    make_eval_replay,
    make_train_env,
    make_eval_env,
    make_logger,
    args,
):
    agent = make_agent()
    train_replay = make_train_replay()
    with preserve_evaluation_state(agent):
        eval_replay = make_eval_replay()
    logger = make_logger()

    logdir = embodied.Path(args.logdir)
    logdir.mkdirs()
    print("Logdir", logdir)
    step = logger.step
    usage = embodied.Usage(**args.usage)
    agg = embodied.Agg()
    train_episodes = defaultdict(embodied.Agg)
    train_epstats = embodied.Agg()
    eval_episodes = defaultdict(embodied.Agg)
    eval_epstats = embodied.Agg()
    evaluation_records = []
    evaluation_lengths = defaultdict(int)

    batch_steps = args.batch_size * args.batch_length
    should_expl = embodied.when.Until(args.expl_until)
    should_train = embodied.when.Ratio(args.train_ratio / batch_steps)
    should_log = embodied.when.Clock(args.log_every)
    should_save = embodied.when.Clock(args.save_every)
    frame_repeat = int(logger.multiplier)
    eval_unit = args.get("eval_unit", "frames")
    if eval_unit not in ("frames", "steps"):
        raise ValueError("eval_unit must be frames or steps")
    interval_repeat = frame_repeat if eval_unit == "frames" else 1
    if args.eval_every > 0 and args.eval_every % interval_repeat:
        raise ValueError("Evaluation interval must represent whole decisions")
    eval_every_steps = int(args.eval_every) // interval_repeat
    should_eval = embodied.when.Every(eval_every_steps, args.eval_initial)

    @embodied.timer.section("log_step")
    def log_step(tran, worker, mode):
        if mode == "eval":
            if tran["is_first"]:
                evaluation_lengths[worker] = 0
            else:
                evaluation_lengths[worker] += 1
        episodes = dict(train=train_episodes, eval=eval_episodes)[mode]
        epstats = dict(train=train_epstats, eval=eval_epstats)[mode]

        episode = episodes[worker]
        episode.add("score", tran["reward"], agg="sum")
        episode.add("length", 1, agg="sum")
        episode.add("rewards", tran["reward"], agg="stack")

        if "success" in tran:
            episode.add("success", tran["success"], agg="sum")
        if "success_subtasks" in tran:
            episode.add("success_subtasks", tran["success_subtasks"], agg="max")

        if tran["is_first"]:
            episode.reset()

        if worker < args.log_video_streams:
            for key in args.log_keys_video:
                if key in tran:
                    episode.add(f"policy_{key}", tran[key], agg="stack")
                    
        for key, value in tran.items():
            if re.match(args.log_keys_sum, key):
                episode.add(key, value, agg="sum")
            if re.match(args.log_keys_avg, key):
                episode.add(key, value, agg="avg")
            if re.match(args.log_keys_max, key):
                episode.add(key, value, agg="max")

        if tran["is_last"]:
            result = episode.result()
            if mode == "eval":
                length = evaluation_lengths[worker]
                record = {
                    "step": int(step), "frame": int(step)*logger.multiplier,
                    "eval_episode": len(evaluation_records),
                    "episode/score": float(result["score"]), "episode/length": length,
                    "results/return": float(result["score"]), "results/episode_length": length,
                }
                for key, value in result.items():
                    if key not in ("score", "length") and np.asarray(value).shape == ():
                        record[f"results/{key}"] = float(value)
                if "log_driving_distance" in result:
                    record["carla_eval/return"] = float(result["score"])
                    record["carla_eval/driving_distance"] = float(result["log_driving_distance"])
                evaluation_records.append(record)
                epstats.add({key: value for key, value in result.items()
                             if key not in ("rewards",) and np.asarray(value).shape == ()})
                return
            logger.add(
                {
                    "score": result["score"],
                    "length": result["length"] - 1,
                },
                prefix="episode",
            )
            logger.add(
                {
                    "return": result.pop("score"),
                    "episode_length": result.pop("length") - 1,
                },
                prefix="results",
            )
            if worker < args.log_video_streams:
                for key in args.log_keys_video:
                    if key in tran:
                        logger.add({"video": result[f"policy_{key}"]}, prefix="results")
            if "success" in result:
                logger.add({"success": result.pop("success")}, prefix="results")
            if "success_subtasks" in result:
                logger.add({"success_subtasks": result.pop("success_subtasks")}, prefix="results")
            rew = result.pop("rewards")
            result["reward_rate"] = (np.abs(rew[1:] - rew[:-1]) >= 0.01).mean()
            epstats.add(result)

    fns = [bind(make_train_env, i) for i in range(args.num_envs)]
    train_driver = embodied.Driver(fns, args.driver_parallel)
    train_driver.on_step(lambda tran, _: step.increment())
    train_driver.on_step(train_replay.add)
    train_driver.on_step(bind(log_step, mode="train"))

    fns = [bind(make_eval_env, i) for i in range(args.get("eval_envs", 1))]
    with preserve_evaluation_state(agent):
        eval_driver = embodied.Driver(fns, args.driver_parallel)
    eval_driver.on_step(eval_replay.add)
    eval_driver.on_step(bind(log_step, mode="eval"))

    train_dataset = agent.dataset(
        embodied.Batch([train_replay.dataset] * args.batch_size)
    )
    with preserve_evaluation_state(agent):
        eval_dataset = agent.dataset(
            embodied.Batch([eval_replay.dataset] * args.batch_size)
        )

    carry = [agent.init_train(args.batch_size)]

    def train_step(tran, worker):
        if len(train_replay) < args.batch_size or step < args.train_fill:
            return
        for _ in range(should_train(step)):
            with embodied.timer.section("dataset_next"):
                batch = next(train_dataset)
            outs, carry[0], mets = agent.train(batch, carry[0])
            agg.add(mets, prefix="train")

    train_driver.on_step(train_step)

    checkpoint = embodied.Checkpoint(logdir / "checkpoint.ckpt", parallel=False)
    checkpoint.step = step
    checkpoint.agent = agent
    checkpoint.train_replay = train_replay
    checkpoint.eval_replay = eval_replay
    class Progress:
        def save(self):
            import jax
            return dict(rng=capture_rng(), ratio_prev=should_train._prev,
                        carry=jax.device_get(carry[0]))
        def load(self, state):
            import jax
            restore_rng(state["rng"])
            should_train._prev = state["ratio_prev"]
            carry[0] = jax.device_put(state["carry"])
    checkpoint.progress = Progress()
    if args.from_checkpoint:
        checkpoint.load(args.from_checkpoint)
    checkpoint.load_or_save()
    should_save(step)  # Register that we just saved.
    for name in ("eval.jsonl", "eval_episodes.jsonl"):
        trim_jsonl(str(logdir/name), int(step))

    print("Start training loop")
    train_policy = lambda *args: agent.policy(
        *args, mode="explore" if should_expl(step) else "train"
    )
    eval_policy = lambda *args: agent.policy(*args, mode="eval")
    train_driver.reset(agent.init_policy)
    stop = StopRequest()
    last_checkpoint = int(step)
    checkpoint_every = int(os.environ.get("TPAMI_CHECKPOINT_EVERY", "10000"))
    last_evaluation_step = None

    def evaluate_policy():
        nonlocal last_evaluation_step
        print("Start evaluation")
        evaluation_records.clear()
        with preserve_evaluation_state(agent):
            eval_driver.reset(agent.init_policy)
            eval_driver(eval_policy, episodes=args.eval_eps)
            logger.add(eval_epstats.result(), prefix="eval_epstats")
            if len(eval_replay) >= args.batch_length:
                logger.add(agent.report(next(eval_dataset)), prefix="eval")
        records = list(evaluation_records)
        if len(records) != args.eval_eps:
            raise RuntimeError(f"Expected {args.eval_eps} evaluation episodes, got {len(records)}")
        summary = {"step": int(step), "frame": int(step)*logger.multiplier,
                   "eval_episodes": len(records)}
        for key in records[0]:
            if key not in ("step", "frame", "eval_episode"):
                summary[key] = float(np.mean([record[key] for record in records if key in record]))
        summary["episode/std_return"] = float(np.std([record["episode/score"] for record in records]))
        append_jsonl(str(logdir/"eval_episodes.jsonl"), records)
        append_jsonl(str(logdir/"eval.jsonl"), [summary])
        logger.add({key: value for key, value in summary.items()
                    if key not in ("step", "frame")}, prefix="evaluation")
        logger.write()
        last_evaluation_step = int(step)

    while step < args.steps and not stop.requested:
        if should_eval(step):
            evaluate_policy()

        until_evaluation = (eval_every_steps - int(step) % eval_every_steps
                            if eval_every_steps > 0 else 10)
        train_driver(train_policy, steps=min(10, until_evaluation))

        if should_log(step):
            logger.add(agg.result())
            logger.add(train_epstats.result(), prefix="epstats")
            if len(train_replay):
                logger.add(agent.report(next(train_dataset)), prefix="report")
            logger.add(embodied.timer.stats(), prefix="timer")
            logger.add(train_replay.stats(), prefix="replay")
            logger.add(usage.stats(), prefix="usage")
            logger.write(fps=True)

        if should_save(step) or int(step) - last_checkpoint >= checkpoint_every or stop.requested:
            checkpoint.save()
            last_checkpoint = int(step)

    if (not stop.requested and eval_every_steps > 0 and
            int(step) % eval_every_steps == 0 and last_evaluation_step != int(step)):
        evaluate_policy()
    checkpoint.save()
    stop.close()
    train_driver.close()
    eval_driver.close()
    logger.close()
