"""Periodic evaluation scheduling and records shared by the release entry points."""
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
from pathlib import Path
import csv
import json

import numpy as np
from checkpointing import capture_rng, restore_rng


def evaluation_interval(task):
    return 5000 if str(task).startswith("carla_") else 10000


@contextmanager
def preserve_evaluation_state(agent=None, torch_rng=False):
    state = capture_rng(torch_rng)
    generator = getattr(agent, "rng", None)
    generator_state = (deepcopy(generator.bit_generator.state)
                       if isinstance(generator, np.random.Generator) else None)
    modes, seen = [], set()
    if torch_rng:
        import torch
        for obj in (agent, getattr(agent, "model", None),
                    getattr(agent, "actor", None), getattr(agent, "critic", None)):
            if isinstance(obj, torch.nn.Module):
                for module in obj.modules():
                    if id(module) not in seen:
                        seen.add(id(module))
                        modes.append((module, module.training))
    had_mean = hasattr(agent, "_prev_mean")
    previous_mean = getattr(agent, "_prev_mean", None)
    previous_mean = (previous_mean.detach().clone() if hasattr(previous_mean, "detach")
                     else deepcopy(previous_mean))
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode
        if generator_state is not None:
            generator.bit_generator.state = generator_state
        if agent is not None:
            if had_mean:
                agent._prev_mean = previous_mean
            elif hasattr(agent, "_prev_mean"):
                del agent._prev_mean
        restore_rng(state)


def isolated_evaluation(torch_rng=False):
    def decorate(function):
        @wraps(function)
        def evaluate(self, *args, **kwargs):
            with preserve_evaluation_state(self.agent, torch_rng):
                return function(self, *args, **kwargs)
        return evaluate
    return decorate


def _native(value):
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return value


def append_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(_native(record), allow_nan=False) + "\n")


def append_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    if exists:
        with path.open(newline="") as stream:
            if next(csv.reader(stream)) != fields:
                raise ValueError(f"Incompatible evaluation columns in {path}")
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def trim_jsonl(path, step):
    path = Path(path)
    if not path.is_file():
        return
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if int(record["step"]) <= step:
            rows.append(record)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
    temporary.replace(path)
