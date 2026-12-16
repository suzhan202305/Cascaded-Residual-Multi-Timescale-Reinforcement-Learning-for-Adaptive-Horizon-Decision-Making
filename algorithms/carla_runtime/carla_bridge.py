"""Connect a learner to a CARLA 0.9.6 client in a separate process."""
import atexit
import json
import multiprocessing
import os
import pickle
from pathlib import Path
import subprocess
import sys

import numpy as np


class CarlaBridge:
    def __init__(self, scenario, seed=0, port=None, traffic_port=None, max_steps=250):
        self.scenario = {'ghost_pedestrian': 'ghost_static'}.get(scenario, scenario)
        if self.scenario not in ('highway', 'ghost_static'):
            raise ValueError(scenario)
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.port = int(port or os.environ.get('CARLA_PORT', '2000'))
        self.traffic_port = int(traffic_port or self.port + 100)
        self._closed = False
        self._last_image = None
        self._timeout = float(os.environ.get('CARLA_TIMEOUT', '180'))
        parent, child = multiprocessing.Pipe()
        self._pipe = parent
        args = dict(scenario=self.scenario, seed=self.seed, port=self.port,
                    traffic_port=self.traffic_port, max_steps=self.max_steps)
        client_python = os.environ.get('CARLA_PYTHON', sys.executable)
        worker = Path(__file__).with_name('carla_worker.py')
        env = dict(os.environ, PYGAME_HIDE_SUPPORT_PROMPT='1', SDL_VIDEODRIVER='dummy')
        if os.environ.get('CARLA_CLIENT_PATH'):
            env['PYTHONPATH'] = os.environ['CARLA_CLIENT_PATH']
        try:
            self._process = subprocess.Popen(
                [client_python, '-u', str(worker), str(child.fileno()), json.dumps(args)],
                pass_fds=(child.fileno(),), env=env, stdout=sys.stderr, stderr=sys.stderr,
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        atexit.register(self.close)
        try:
            self.metadata = self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        if not self._pipe.poll(self._timeout):
            raise TimeoutError('CARLA client did not answer on dedicated port %s' % self.port)
        try:
            message = pickle.loads(self._pipe.recv_bytes(), encoding="latin1")
        except EOFError as error:
            raise RuntimeError("CARLA client exited. Check its Python dependencies and server port.") from error
        if 'error' in message:
            raise RuntimeError(message['error'])
        return message

    def _request(self, op, **kwargs):
        self._pipe.send_bytes(pickle.dumps(dict(op=op, **kwargs), protocol=2))
        return self._receive()

    def _decode(self, packet):
        pixels = packet.pop('pixels')
        if isinstance(pixels, str):
            pixels = pixels.encode('latin1')
        image = np.frombuffer(pixels, np.uint8).reshape(64, 64, 3).copy()
        self._last_image = image
        return image, packet

    def reset(self, seed=None):
        return self._decode(self._request('reset', seed=seed))

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('Expected finite [steer, throttle_brake] action, got %r' % action)
        return self._decode(self._request('step', action=np.clip(action, -1, 1).tolist()))

    def render(self):
        return self._last_image.copy()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if getattr(self, '_process', None) is not None:
            if self._process.poll() is None:
                try:
                    self._pipe.send_bytes(pickle.dumps({'op': 'close'}, protocol=2))
                    if self._pipe.poll(10):
                        self._pipe.recv_bytes()
                    self._process.wait(timeout=10)
                except (OSError, EOFError, subprocess.TimeoutExpired):
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait(timeout=5)
            self._pipe.close()
