"""ResNet policy/value network (AlphaZero style) and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .game import COLS, NUM_ACTIONS, ROWS, encode

IN_PLANES = 3


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class PolicyValueNet(nn.Module):
    """Conv stem -> N residual blocks -> (policy head, value head).

    ``forward`` returns raw policy logits ``(B, 7)`` and a value in ``[-1, 1]``
    ``(B,)`` from the perspective of the player to move.
    """

    def __init__(self, channels: int = 64, num_blocks: int = 5):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.stem = nn.Sequential(
            nn.Conv2d(IN_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[ResBlock(channels) for _ in range(num_blocks)])

        self.policy_conv = nn.Conv2d(channels, 2, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * ROWS * COLS, NUM_ACTIONS)

        self.value_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(ROWS * COLS, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.tower(self.stem(x))
        p = F.relu(self.policy_bn(self.policy_conv(h))).flatten(1)
        logits = self.policy_fc(p)
        v = F.relu(self.value_bn(self.value_conv(h))).flatten(1)
        v = torch.tanh(self.value_fc2(F.relu(self.value_fc1(v)))).squeeze(1)
        return logits, v

    def net_config(self) -> dict:
        return {"channels": self.channels, "num_blocks": self.num_blocks}


class NetEvaluator:
    """Callable used by MCTS: batch of canonical boards -> (logits, values) numpy."""

    def __init__(self, net: PolicyValueNet, device: torch.device):
        self.net = net
        self.device = device

    @torch.inference_mode()
    def __call__(self, boards: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        x = torch.from_numpy(encode(boards)).to(self.device)
        logits, values = self.net(x)
        return logits.float().cpu().numpy(), values.float().cpu().numpy()


def pick_device(name: str = "auto") -> torch.device:
    """``auto`` = CUDA if present else CPU. (MPS is opt-in: for this small network and the
    small inference batches used by MCTS it is slower than the CPU.)"""
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_model(path: Path, net: PolicyValueNet, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"net_config": net.net_config(), "state_dict": net.state_dict(), **extra}, path)


def load_model(path: Path, device: torch.device) -> PolicyValueNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = PolicyValueNet(**ckpt["net_config"]).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net
