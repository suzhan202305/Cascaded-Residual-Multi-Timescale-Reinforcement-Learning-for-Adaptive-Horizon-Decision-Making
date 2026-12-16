import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # <--- 新增这行，关闭贪婪预分配
import pickle
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from checkpointing import Checkpoint, StopRequest, capture_rng, restore_rng, trim_csv, atomic_dump
from evaluation_protocol import evaluation_interval, preserve_evaluation_state, append_jsonl, trim_jsonl
from flax import serialization
from absl import app, flags
from functools import partial

import numpy as np
import jax
import tqdm
import csv          # 用于记录数据
import time         # 用于生成唯一的文件夹名称
import gymnasium as gym
from ml_collections import config_flags

import sac as learner
LOSS_REDUCTION = getattr(learner, "CRITIC_LOSS_REDUCTION", "sum_twins_then_mean_batch")
from jaxrl_m.evaluation import supply_rng, evaluate, flatten, EpisodeMonitor
from jaxrl_m.dataset import ReplayBuffer


FLAGS = flags.FLAGS
config_flags.DEFINE_config_dict('config', learner.get_default_config(), lock_config=False)
flags.DEFINE_string('env_name', 'h1hand-kitchen-v0', 'Environment name.')
flags.DEFINE_string('save_dir', './logs', 'Logging dir.') # 默认存放到 ./logs
flags.DEFINE_integer('seed', np.random.choice(1000000), 'Random seed.')
flags.DEFINE_integer('eval_episodes', 10, 'Number of episodes used for evaluation.')
flags.DEFINE_integer('log_interval', 4000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', None, 'Evaluation interval: HB/DMC 10000 frames; CARLA 5000 decision steps.')
flags.DEFINE_integer('batch_size', 64, 'Mini batch size.')
flags.DEFINE_integer('max_steps', int(2e6), 'Number of training steps.')
flags.DEFINE_integer('start_steps', int(1e4), 'Number of initial exploration steps.')


def make_benchmark_env(env_name, evaluation=False, **kwargs):
    if env_name.startswith("carla_"):
        from carla_runtime import CarlaEnv

        return CarlaEnv(env_name, seed=FLAGS.seed + int(evaluation), evaluation=evaluation, **kwargs)
    if env_name.startswith("dm_control/"):
        from jaxrl_m.dmc_visual import DMCVisualEnv
        return DMCVisualEnv(env_name, seed=FLAGS.seed, **kwargs)
    import humanoid_bench  # Register HumanoidBench tasks only when needed.
    return gym.make(env_name, **kwargs)


def _record_learner_protocol(checkpoint, visual=False):
    protocol = dict(critic_loss_reduction=LOSS_REDUCTION,
                    critic_feature_layout=learner.CRITIC_FEATURE_LAYOUT)
    if visual:
        protocol["visual_architecture"] = learner.VISUAL_ARCHITECTURE
    source = (checkpoint.path if checkpoint.resume in ("auto", "never")
              else Path(checkpoint.resume))
    if checkpoint.resume != "never" and source.exists():
        marker = source.parent / "learner_protocol.json"
        if not marker.exists() or json.loads(marker.read_text()) != protocol:
            raise ValueError("Checkpoint uses a different SAC critic architecture or loss reduction; "
                             "choose a new run directory and preserve the old run.")
    atomic_dump(checkpoint.directory / "learner_protocol.json", protocol, kind="json")


def main(_):
    seed_all = FLAGS.env_name == "dm_control/cheetah-run-v0"
    if FLAGS.eval_interval is None:
        FLAGS.eval_interval = evaluation_interval(FLAGS.env_name)
    frame_repeat = (4 if FLAGS.env_name.startswith("carla_") else
                    2 if FLAGS.env_name.startswith("dm_control/") else 1)
    interval_repeat = 1 if FLAGS.env_name.startswith("carla_") else frame_repeat
    if FLAGS.eval_interval < 1 or FLAGS.eval_episodes < 1 or FLAGS.eval_interval % interval_repeat:
        raise ValueError("Evaluation interval must be positive and represent whole decisions")
    eval_every_steps = FLAGS.eval_interval // interval_repeat
    save_dir=Path(os.environ.get("TPAMI_RUN_DIR",FLAGS.save_dir))
    save_dir.mkdir(parents=True,exist_ok=True)
    config=FLAGS.config.to_dict()
    signature=dict(algorithm="sac",task=FLAGS.env_name,seed=FLAGS.seed,
                   batch_size=FLAGS.batch_size,config=config,
                   critic_loss_reduction=LOSS_REDUCTION,
                   critic_feature_layout=learner.CRITIC_FEATURE_LAYOUT)
    carla = FLAGS.env_name.startswith("carla_")
    visual = carla or FLAGS.env_name.startswith("dm_control/")
    if visual:
        signature["observation_mode"] = "pixels_64_three_cameras_repeat4" if carla else "pixels_84_stack3_repeat2"
        signature["visual_architecture"] = learner.VISUAL_ARCHITECTURE
        signature["feature_dim"] = config.get("feature_dim", 50)
    if seed_all:
        signature["diagnostic_seed_all"] = True  # Preserve the training checkpoint key.
    checkpoint=Checkpoint(save_dir,signature,kind="pickle")
    _record_learner_protocol(checkpoint, visual=visual)
    restored=checkpoint.load()
    if restored:
        for name in ["eval_metrics.csv","train_metrics.csv"]:
            trim_csv(save_dir/name,restored["step"])
        trim_jsonl(save_dir/"eval_episodes.jsonl", int(restored["step"]))
    atomic_dump(save_dir/"config.pkl",FLAGS.flag_values_dict())
    kwargs={"policy_path":None} if FLAGS.env_name=="h1hand-package-v0" else {}
    env=EpisodeMonitor(make_benchmark_env(FLAGS.env_name,**kwargs))
    eval_env=EpisodeMonitor(make_benchmark_env(FLAGS.env_name,evaluation=True,render_mode="rgb_array",**kwargs))
    if seed_all:
        np.random.seed(FLAGS.seed)
        env.action_space.seed(FLAGS.seed)
        env.observation_space.seed(FLAGS.seed)
        if not carla:
            eval_env.reset(seed=FLAGS.seed+10000)
    example_transition=dict(observations=env.observation_space.sample(),
        actions=env.action_space.sample(),rewards=0.0,masks=1.0,
        next_observations=env.observation_space.sample())
    replay_buffer=ReplayBuffer.create(example_transition,size=int(1e6))
    agent=learner.create_learner(FLAGS.seed,example_transition["observations"][None],
        example_transition["actions"][None],max_steps=FLAGS.max_steps,**config)
    obs, _ = env.reset(seed=FLAGS.seed) if seed_all else env.reset()
    exploration_rng=jax.random.PRNGKey(0)
    step=0
    if restored:
        agent=serialization.from_state_dict(agent,restored["agent"])
        agent=jax.device_put(agent)
        replay_buffer.load_state_dict(restored["replay"])
        exploration_rng=jax.device_put(restored["exploration_rng"])
        step=int(restored["step"])
        restore_rng(restored["rng"])
    stop=StopRequest()
    eval_path=save_dir/"eval_metrics.csv"
    has_eval=eval_path.exists() and eval_path.stat().st_size>0
    eval_columns = ["step", "return", "episode_length", "success", "success_subtasks"]
    if carla:
        eval_columns.append("driving_distance")
        if has_eval:
            with eval_path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                old_rows = list(reader) if "driving_distance" not in reader.fieldnames else None
            if old_rows is not None:
                temp = eval_path.with_suffix(".csv.tmp")
                with temp.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=eval_columns)
                    writer.writeheader()
                    writer.writerows(old_rows)
                temp.replace(eval_path)
    eval_columns.append("frame")
    if has_eval:
        with eval_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader) if "frame" not in reader.fieldnames else None
        if rows is not None:
            for row in rows:
                row["frame"] = int(float(row["step"]))*frame_repeat
            with eval_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=eval_columns)
                writer.writeheader()
                writer.writerows(rows)
    eval_file=eval_path.open("a",newline="")
    eval_writer=csv.writer(eval_file)
    if not has_eval:eval_writer.writerow(eval_columns)
    train_file=None
    train_writer=None
    def save_checkpoint():
        eval_file.flush()
        if train_file:train_file.flush()
        checkpoint.save(dict(agent=jax.device_get(serialization.to_state_dict(agent)),
            replay=replay_buffer.state_dict(),step=step,
            exploration_rng=np.asarray(exploration_rng),rng=capture_rng()),step)
    if not restored:save_checkpoint()
    for i in tqdm.tqdm(range(step+1,FLAGS.max_steps+1),smoothing=.1,dynamic_ncols=True):
        if stop.requested:break
        if i<FLAGS.start_steps:
            action=env.action_space.sample()
        else:
            exploration_rng,key=jax.random.split(exploration_rng)
            action=agent.sample_actions(obs,seed=key)
        next_obs,reward,terminated,truncated,info=env.step(action)
        replay_buffer.add_transition(dict(observations=obs,actions=action,rewards=reward,
            masks=float(not terminated),next_observations=next_obs))
        obs=next_obs
        if terminated or truncated:obs,_=env.reset()
        if replay_buffer.size>=FLAGS.start_steps:
            batch=replay_buffer.sample(FLAGS.batch_size)
            before_update=agent
            agent,update_info=agent.update(batch)
            if i%FLAGS.log_interval==0:
                metrics={k:float(np.asarray(v).mean()) for k,v in update_info.items()}
                if train_writer is None:
                    path=save_dir/"train_metrics.csv"
                    exists=path.exists() and path.stat().st_size>0
                    headers=["step"]+list(metrics)
                    if exists:
                        with path.open(newline="") as stream:headers=next(csv.reader(stream))
                    train_file=path.open("a",newline="")
                    train_writer=csv.DictWriter(train_file,fieldnames=headers)
                    if not exists:train_writer.writeheader()
                train_writer.writerow(dict(step=i,**metrics))
                train_file.flush()
        if i%eval_every_steps==0:
            records = []
            with preserve_evaluation_state():
                policy_fn=partial(supply_rng(agent.sample_actions),temperature=0.0)
                result=evaluate(policy_fn,eval_env,num_episodes=FLAGS.eval_episodes,
                                episode_callback=records.append)
            append_jsonl(save_dir/"eval_episodes.jsonl",
                         [dict(step=i, frame=i*frame_repeat, **record) for record in records])
            eval_row = [i, result.get("episode.return", 0),
                        result.get("episode.length", 0), result.get("success", 0),
                        result.get("success_subtasks", 0)]
            if carla:
                eval_row.append(result["final.driving_distance"])
            eval_row.append(i*frame_repeat)
            eval_writer.writerow(eval_row)
            eval_file.flush()
            print(f"Step {i} | Eval Return: {result.get('episode.return',0):.2f}",flush=True)
        step=i
        if checkpoint.due(step) or stop.requested:save_checkpoint()
    save_checkpoint()
    stop.close()
    eval_file.close()
    if train_file:train_file.close()
    env.close()
    eval_env.close()

if __name__ == '__main__':
    app.run(main)