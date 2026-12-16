"""Atomic training checkpoints shared by the maintained TPAMI entry points."""
import os
import json
import sys
import pickle
import random
import signal
import time
from pathlib import Path

import numpy as np


def atomic_dump(path, value, kind="pickle"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("wb") as stream:
            if kind == "json":
                stream.write(json.dumps(value,indent=2).encode())
            elif kind == "torch":
                import torch
                torch.save(value, stream)
            else:
                pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temp.exists():
            temp.unlink()


def capture_rng(torch_rng=False):
    state = {"python": random.getstate(), "numpy": np.random.get_state()}
    if torch_rng:
        import torch
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_initialized():
            state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "torch" in state:
        import torch
        torch.set_rng_state(state["torch"].cpu())
        if "cuda" in state:
            if len(state["cuda"]) != torch.cuda.device_count():
                raise ValueError("Checkpoint CUDA device count differs from this run")
            torch.cuda.set_rng_state_all(state["cuda"])


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def agent_state(agent):
    """Include target networks, all optimizers, scale estimators and method counters."""
    import torch
    modules, optimizers, stateful, values = {}, {}, {}, {}
    for key, value in vars(agent).items():
        if isinstance(value, torch.nn.Module):
            modules[key] = cpu_tree(value.state_dict())
        elif isinstance(value, torch.optim.Optimizer):
            optimizers[key] = cpu_tree(value.state_dict())
        elif key != "cfg" and callable(getattr(value, "state_dict", None)):
            stateful[key] = cpu_tree(value.state_dict())
        elif isinstance(value, (torch.Tensor, np.ndarray, int, float, bool, str, dict, list, tuple)) or value is None:
            if key not in ["device"]:
                values[key] = cpu_tree(value)
    return dict(modules=modules, optimizers=optimizers, stateful=stateful, values=values)


def load_agent_state(agent, state):
    import torch
    for group in ["modules", "optimizers", "stateful"]:
        for key, value in state[group].items():
            getattr(agent, key).load_state_dict(value)
    for key, value in state.get("values", {}).items():
        current = getattr(agent, key, None)
        if isinstance(value, torch.Tensor):
            device = current.device if isinstance(current, torch.Tensor) else getattr(agent, "device", "cpu")
            value = value.to(device)
        setattr(agent, key, value)


class Checkpoint:
    def __init__(self, directory, signature, kind="torch", every=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / ("latest.pt" if kind == "torch" else "latest.pkl")
        self.signature = signature
        self.kind = kind
        self.every = int(every or os.environ.get("TPAMI_CHECKPOINT_EVERY", "10000"))
        if self.every < 1:
            raise ValueError("Checkpoint interval must be positive")
        self.last_step = 0
        self.started = time.monotonic()
        self.elapsed_base = 0.0
        self.resume = os.environ.get("TPAMI_RESUME", "auto")
        if self.resume == "never" and self.path.exists():
            raise FileExistsError(f"Existing run: {self.path}; use auto resume or a new run directory")

    def load(self):
        source = self.path if self.resume in ["auto", "never"] else Path(self.resume)
        if self.resume == "never":
            return None
        if not source.exists():
            if self.resume != "auto":
                raise FileNotFoundError(source)
            return None
        if self.kind == "torch":
            import torch
            state = torch.load(source, map_location="cpu", weights_only=False)
        else:
            with source.open("rb") as stream:
                state = pickle.load(stream)
        if state.get("format") != 1 or state.get("signature") != self.signature:
            raise ValueError(f"Checkpoint configuration differs from this run: {source}")
        self.last_step = int(state["step"])
        self.elapsed_base = state.get("runtime_seconds",0.0)
        self.started = time.monotonic()
        print(f"Restored checkpoint at step {self.last_step}: {source}", flush=True)
        return state["state"]

    def due(self, step):
        return step - self.last_step >= self.every

    def save(self, state, step):
        metadata=dict(step=int(step),saved_at=time.time(),checkpoint=self.path.name,
            runtime_seconds=self.elapsed_base+time.monotonic()-self.started)
        torch=sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            metadata.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        atomic_dump(self.path,dict(format=1,signature=self.signature,state=state,**metadata),self.kind)
        atomic_dump(self.directory/"checkpoint.json",metadata,kind="json")
        self.last_step = int(step)
        print(f"Saved checkpoint at step {step}: {self.path}", flush=True)


class StopRequest:
    """Finish the current safe update before handling SIGINT or SIGTERM."""
    def __init__(self):
        self.requested = False
        self.previous = {}
        for sig in [signal.SIGINT, signal.SIGTERM]:
            self.previous[sig] = signal.signal(sig, self._request)

    def _request(self, signum, frame):
        self.requested = True
        print(f"Signal {signum}: saving at the next safe training boundary", flush=True)

    def close(self):
        for sig, previous in self.previous.items():
            signal.signal(sig, previous)


def trim_csv(path, step, key="step"):
    """Remove records newer than the restored training state before appending."""
    import csv
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [row for row in reader if float(row[key]) <= step]
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
