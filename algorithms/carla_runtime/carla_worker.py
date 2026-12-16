# -*- coding: utf-8 -*-
from __future__ import print_function
"""Run the original Highway and Ghost Pedestrian environments under CARLA 0.9.6."""
import json
try:
    from multiprocessing.connection import Connection
except ImportError:
    from _multiprocessing import Connection
import random
import sys
import traceback

import carla
import numpy as np
from PIL import Image


def main():
    pipe = Connection(int(sys.argv[1]))
    cfg = json.loads(sys.argv[2])
    raw = None
    try:
        client = carla.Client('127.0.0.1', int(cfg['port']))
        client.set_timeout(20)
        version = client.get_server_version()
        if not version.startswith('0.9.6') or not client.get_client_version().startswith('0.9.6'):
            raise RuntimeError('CARLA client/server must both be 0.9.6: %s / %s' %
                               (client.get_client_version(), version))
        seed = int(cfg['seed'])
        random.seed(seed)
        np.random.seed(seed)
        from scenarios.carla_env import CarlaEnv
        raw = CarlaEnv(render_display=0, rl_image_size=84, num_cameras=1,
                       max_episode_steps=1000, frame_skip=4,
                       port=cfg['port'], trafficManagerPort=cfg['traffic_port'],
                       scenarios=cfg['scenario'], vlm_use=False, multi_task=False)
        frame_events=[]
        simulator_step=raw._simulator_step
        def observed_simulator_step(*args, **kwargs):
            result=simulator_step(*args, **kwargs)
            frame_events.append(dict(result[3]))
            return result
        raw._simulator_step=observed_simulator_step
        steps = 0
        total_distance = 0.
        collided = False
        pipe.send(dict(server_version=version, client_version=client.get_client_version(),
                       map=raw.world.get_map().name.rsplit("/", 1)[-1], raw_shape=[3, 84, 84], image_shape=[64, 64, 3],
                       observation_shape=[64, 64, 9], frame_stack=3,
                       action_repeat=4, episode_steps=cfg['max_steps'], cameras=1,
                       reward='native_scenario', scenario=cfg['scenario']))

        def termination_reason(info):
            return str(info.get('reason_each_episode_ended', ''))

        def packet(obs, info, reward=0., terminated=False, truncated=False):
            # One front-facing RGB frame; the learner wrapper stacks three times.
            image = np.asarray(obs, dtype=np.uint8).transpose(1, 2, 0)
            image = np.array(Image.fromarray(image).resize(
                (64, 64), getattr(Image, 'Resampling', Image).BILINEAR))
            return dict(pixels=image.tobytes(), reward=float(reward),
                        terminated=bool(terminated), truncated=bool(truncated),
                        distance=float(info.get('distance', 0.)),
                        episode_distance=float(total_distance),
                        crash_intensity=float(info.get('crash_intensity', 0.)),
                        episode_collision=bool(collided),
                        reason=termination_reason(info),
                        agent_steps=steps, environment_steps=int(raw.count),
                        action_frames=int(info.get("action_frames", 0)))

        while True:
            request = pipe.recv()
            if request['op'] == 'close':
                break
            if request['op'] == 'reset':
                next_seed = request.get('seed')
                if next_seed is not None:
                    random.seed(int(next_seed))
                    np.random.seed(int(next_seed))
                del raw._collision_intensities_during_last_time_step[:]
                raw.collide_count = 0
                raw.lane_invasion_count = 0
                if raw.initial_observation is not None and next_seed in (None, seed):
                    obs, info = raw.initial_observation
                else:
                    obs, info = raw.reset()
                raw.initial_observation = None
                # Reset frames initialize the cameras before controlled transitions.
                raw.count = 0
                raw.dist_s = 0.
                raw.return_ = 0.
                del raw._collision_intensities_during_last_time_step[:]
                del frame_events[:]
                steps, total_distance, collided = 0, 0., False
                if cfg['scenario'] == 'ghost_static':
                    actors=[getattr(raw, name, None) for name in
                            ['walker_probe', 'walker_probe2', 'walker_probe3']]
                    if any(x is None or not x.is_alive for x in actors):
                        raise RuntimeError('Incomplete Ghost scenario: all 3 pedestrians must exist')
                pipe.send(packet(obs, info))
            elif request['op'] == 'step':
                before_count=int(raw.count)
                del frame_events[:]
                obs, reward, done, info = raw.step(np.asarray(request['action'], np.float32))
                # Keep the final-frame distance for the benchmark's driving metric.
                info=dict(info)
                info['crash_intensity']=sum(float(x.get('crash_intensity',0.)) for x in frame_events)
                info['action_frames']=int(raw.count)-before_count
                steps += 1
                total_distance=float(raw.dist_s)
                collided |= float(info.get('crash_intensity', 0.)) > 0
                reason = termination_reason(info)
                horizon = reason in ('success', 'success: I have reached the episode horizon.')
                terminated = bool(done and not horizon)
                truncated = bool((steps >= cfg['max_steps'] or horizon) and not terminated)
                pipe.send(packet(obs, info, reward, terminated, truncated))
            else:
                raise ValueError('Unknown CARLA operation %s' % request['op'])
    except EOFError:
        traceback.print_exc(file=sys.stderr)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        try:
            pipe.send({'error': traceback.format_exc()})
        except (OSError, EOFError):
            pass
    finally:
        if raw is not None:
            try:
                raw.finish()
                settings=raw.world.get_settings()
                settings.synchronous_mode=False
                raw.world.apply_settings(settings)
            except Exception:
                traceback.print_exc()
        try:
            pipe.send({'closed': True})
        except (OSError, EOFError):
            pass
        pipe.close()


if __name__ == '__main__':
    main()
