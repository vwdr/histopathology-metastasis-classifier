from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling for binary logits."""

    def __init__(self) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, max_iter: int = 200) -> float:
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.LBFGS([self.log_temperature], lr=0.1, max_iter=max_iter)

        logits = logits.detach()
        targets = targets.detach()

        def closure():
            optimizer.zero_grad()
            scaled_logits = self.forward(logits)
            loss = criterion(scaled_logits, targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.detach().cpu().item())



def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return logits / float(temperature)
