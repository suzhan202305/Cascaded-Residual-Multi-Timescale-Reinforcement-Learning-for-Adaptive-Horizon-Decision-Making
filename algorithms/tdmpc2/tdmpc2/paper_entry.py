from tdmpc2.agents.ours import TDMPC2
from tdmpc2.buffers.multistep import Buffer


def create_agent(cfg):
    if cfg.get("agent_variant", "ours") not in ("ours", "paper"):
        raise ValueError("This package contains the cascaded residual agent.")
    return TDMPC2(cfg)


def create_buffer(cfg):
    return Buffer(cfg)
