from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class CandidateKnowledgeFusion(nn.Module):

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.query_proj = nn.Linear(feature_dim, hidden_dim)
        self.candidate_proj = nn.Linear(feature_dim, hidden_dim)
        self.score = nn.Sequential(nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1, bias=False))

    def forward(self, visible: torch.Tensor, candidates: torch.Tensor,
                candidate_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if candidates.ndim != 3 or candidate_mask.shape != candidates.shape[:2]:
            raise ValueError("candidate tensor/mask shape mismatch")
        if candidates.shape[1] == 0:
            raise ValueError("candidate K must be >=1")
        scores = self.score(self.query_proj(visible).unsqueeze(1) + self.candidate_proj(candidates)).squeeze(-1)
        mask = candidate_mask.bool()
        valid = mask.any(dim=1)
        safe_mask = mask.clone()
        safe_mask[~valid, 0] = True
        scores = scores.masked_fill(~safe_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1) * mask.to(dtype=scores.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        knowledge = torch.sum(weights.unsqueeze(-1) * candidates, dim=1)

        return F.normalize(knowledge, dim=-1), weights


class KGMC(nn.Module):

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.visible_proj = nn.Linear(feature_dim, hidden_dim)
        self.knowledge_proj = nn.Linear(feature_dim, hidden_dim)
        self.gate = nn.Sequential(nn.Linear(feature_dim * 2, hidden_dim), nn.Sigmoid())
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, visible: torch.Tensor, knowledge: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat([visible, knowledge], dim=-1))
        hidden = gate * self.visible_proj(visible) + (1 - gate) * self.knowledge_proj(knowledge)
        return F.normalize(self.predictor(hidden), dim=-1)


class VisibleOnlyCompletion(nn.Module):


    def __init__(self, feature_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.visible_proj = nn.Linear(feature_dim, hidden_dim)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, visible: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.predictor(self.visible_proj(visible)), dim=-1)
