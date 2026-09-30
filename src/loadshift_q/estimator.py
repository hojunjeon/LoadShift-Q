import torch
from torch import nn

class TemporalEstimator(nn.Module):
    """Causal temporal estimator for [mass ratio, CoM shift, CoM-shift velocity]."""

    def __init__(self, width: int = 49, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv1d(width, channels, kernel_size=5, padding=0)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=5, padding=0)
        self.act = nn.ELU()
        self.head = nn.Sequential(
            nn.Linear(channels, 64),
            nn.ELU(),
            nn.Linear(64, 3),
        )

    @staticmethod
    def _left_pad(x: torch.Tensor, amount: int = 4) -> torch.Tensor:
        return torch.nn.functional.pad(x, (amount, 0))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if history.ndim != 3:
            raise ValueError("history must be [batch,time,features]")
        x = history.transpose(1, 2)
        x = self.act(self.conv1(self._left_pad(x)))
        x = self.act(self.conv2(self._left_pad(x)))
        z = self.head(x[:, :, -1])
        mass_ratio = torch.nn.functional.softplus(z[:, :1])
        return torch.cat((mass_ratio, z[:, 1:]), dim=-1)

def estimator_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    scale = target.new_tensor([0.30, 0.05, 0.20])
    return torch.nn.functional.smooth_l1_loss(pred / scale, target / scale)

def conditioning(
    variant: str,
    history: torch.Tensor,
    oracle_state: torch.Tensor,
    estimator: TemporalEstimator | None,
) -> torch.Tensor:
    if variant == "oracle":
        return oracle_state
    if variant == "proposed":
        if estimator is None:
            raise ValueError("proposed variant requires estimator")
        return estimator(history)
    return torch.zeros_like(oracle_state)
