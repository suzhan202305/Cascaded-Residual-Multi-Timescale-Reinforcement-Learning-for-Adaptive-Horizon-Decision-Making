import collections
import concurrent.futures
import json
import os
import re
import time
import pathlib

import numpy as np

from . import basics
from . import path
from . import timer


class Logger:
    def __init__(self, step, outputs, multiplier=1):
        assert outputs, "Provide a list of logger outputs."
        self.step = step
        self.outputs = outputs
        self.multiplier = multiplier
        self._last_step = None
        self._last_time = None
        self._metrics = []

    @timer.section("logger_add")
    def add(self, mapping, prefix=None):
        mapping = dict(mapping)
        # print('logger add:', len(mapping))
        assert len(mapping) <= 1000, list(mapping.keys())
        for key in mapping.keys():
            assert len(key) <= 200, (len(key), key[:200] + "...")
        step = int(self.step) * self.multiplier
        for name, value in mapping.items():
            name = f"{prefix}/{name}" if prefix else name
            if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, str):
                value = str(value)
            if not isinstance(value, (str, pathlib.Path)):
                value = np.asarray(value)
                if len(value.shape) not in (0, 1, 2, 3, 4):
                    raise ValueError(
                        f"Shape {value.shape} for name '{name}' cannot be "
                        "interpreted as scalar, vector, image, or video."
                    )
            self._metrics.append((step, name, value))

    def scalar(self, name, value):
        value = np.asarray(value)
        assert len(value.shape) == 0, value.shape
        self.add({name: value})

    def vector(self, name, value):
        value = np.asarray(value)
        assert len(value.shape) == 1, value.shape
        self.add({name: value})

    def image(self, name, value):
        value = np.asarray(value)
        assert len(value.shape) in (2, 3), value.shape
        self.add({name: value})

    def video(self, name, value):
        value = np.asarray(value)
        assert len(value.shape) == 4, value.shape
        self.add({name: value})

    def text(self, name, value):
        assert isinstance(value, str), (type(value), str(value)[:100])
        self.add({name: value})

    @timer.section("logger_write")
    def write(self, fps=False):
        if fps:
            value = self._compute_fps()
            if value is not None:
                self.scalar("fps", value)
        if not self._metrics:
            return
        for output in self.outputs:
            output(tuple(self._metrics))
        self._metrics.clear()

    def close(self):
        self.write()
        for output in self.outputs:
            if hasattr(output, "wait"):
                try:
                    output.wait()
                except Exception as e:
                    print(f"Error waiting on output: {e}")

    def _compute_fps(self):
        step = int(self.step) * self.multiplier
        if self._last_step is None:
            self._last_time = time.time()
            self._last_step = step
            return None
        steps = step - self._last_step
        duration = time.time() - self._last_time
        self._last_time += duration
        self._last_step = step
        return steps / duration


class AsyncOutput:
    def __init__(self, callback, parallel=True):
        self._callback = callback
        self._parallel = parallel
        if parallel:
            self._worker = concurrent.futures.ThreadPoolExecutor(1, "logger_async")
            self._future = None

    def wait(self):
        if self._parallel and self._future:
            concurrent.futures.wait([self._future])

    def __call__(self, summaries):
        if self._parallel:
            self._future and self._future.result()
            self._future = self._worker.submit(self._callback, summaries)
        else:
            self._callback(summaries)


class TerminalOutput:
    def __init__(self, pattern=r".*", name=None, limit=50):
        self._pattern = (pattern != r".*") and re.compile(pattern)
        self._name = name
        self._limit = limit

    @timer.section("terminal")
    def __call__(self, summaries):
        step = max(s for s, _, _, in summaries)
        scalars = {
            k: float(v)
            for _, k, v in summaries
            if isinstance(v, np.ndarray) and len(v.shape) == 0
        }
        if self._pattern:
            scalars = {k: v for k, v in scalars.items() if self._pattern.search(k)}
        else:
            truncated = 0
            if len(scalars) > self._limit:
                truncated = len(scalars) - self._limit
                scalars = dict(list(scalars.items())[: self._limit])
        formatted = {k: self._format_value(v) for k, v in scalars.items()}
        if self._name:
            header = f'{"-"*20}[{self._name} Step {step}]{"-"*20}'
        else:
            header = f'{"-"*20}[Step {step}]{"-"*20}'
        if formatted:
            content = " / ".join(f"{k} {v}" for k, v in formatted.items())
        else:
            content = "No metrics."
        if self._pattern:
            content += f"\n(Filtered by '{self._pattern.pattern}')"
        elif truncated:
            content += f"\n({truncated} more entries truncated;"
            content += " filter to see specific keys.)"
        basics.print_(f"{header}\n{content}", flush=True)

    def _format_value(self, value):
        value = float(value)
        if value == 0:
            return "0"
        elif 0.01 < abs(value) < 10000:
            value = f"{value:.2f}"
            value = value.rstrip("0")
            value = value.rstrip("0")
            value = value.rstrip(".")
            return value
        else:
            value = f"{value:.1e}"
            value = value.replace(".0e", "e")
            value = value.replace("+0", "")
            value = value.replace("+", "")
            value = value.replace("-0", "-")
        return value


class JSONLOutput(AsyncOutput):
    def __init__(
        self,
        logdir,
        filename="metrics.jsonl",
        pattern=r".*",
        strings=False,
        parallel=True,
    ):
        super().__init__(self._write, parallel)
        self._pattern = re.compile(pattern)
        self._strings = strings
        logdir = path.Path(logdir)
        logdir.mkdirs()
        self._filename = logdir / filename

    @timer.section("jsonl")
    def _write(self, summaries):
        bystep = collections.defaultdict(dict)
        for step, name, value in summaries:
            if not self._pattern.search(name):
                continue
            if isinstance(value, str) and self._strings:
                bystep[step][name] = value
            if isinstance(value, np.ndarray) and len(value.shape) == 0:
                bystep[step][name] = float(value)
        lines = "".join(
            [
                json.dumps({"step": step, **scalars}) + "\n"
                for step, scalars in bystep.items()
            ]
        )
        basics.print_(f"Writing metrics: {self._filename}")
        with self._filename.open("a") as f:
            f.write(lines)
