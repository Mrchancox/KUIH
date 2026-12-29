from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class FMBUM(nn.Module):


    def __init__(self, hidden_dim: int, num_classes: int,
                 logit_scale: float = 8.0, seed: int = 2025):
        super().__init__()
        if num_classes < 2:
            raise ValueError("FMBUM requires at least two semantic classes")
        if logit_scale <= 0:
            raise ValueError("fmbum_logit_scale must be > 0")
        self.logit_scale = float(logit_scale)


        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(features, dim=-1)
        return torch.sigmoid(self.classifier(normalized) * self.logit_scale)


def train_credibility(membership: torch.Tensor,
                      labels: torch.Tensor) -> torch.Tensor:


    if membership.ndim != 2 or membership.shape != labels.shape:
        raise ValueError("FMBUM membership/labels shape mismatch")
    positives = labels > 0.5
    negatives = ~positives
    pos_max = membership.masked_fill(~positives, float("-inf")).amax(dim=1, keepdim=True)
    neg_max = membership.masked_fill(~negatives, float("-inf")).amax(dim=1, keepdim=True)
    pos_max = torch.where(positives.any(dim=1, keepdim=True), pos_max, torch.zeros_like(pos_max))
    neg_max = torch.where(negatives.any(dim=1, keepdim=True), neg_max, torch.zeros_like(neg_max))
    necessity = torch.where(positives, 1.0 - neg_max, 1.0 - pos_max)
    return 0.5 * (membership + necessity)


def fmbum_loss(m_image: torch.Tensor, m_text: torch.Tensor,
                          labels: torch.Tensor, variant: str = "original") -> torch.Tensor:


    if variant not in ("original", "balanced"):
        raise ValueError("fmbum_variant must be original or balanced")
    if labels.ndim != 2:
        raise ValueError("labels must have [B,C] shape")
    pos = (labels > 0.5).to(dtype=labels.dtype)
    neg = 1.0 - pos

    def one(membership: torch.Tensor) -> torch.Tensor:
        credible = train_credibility(membership, labels)
        sq = (credible - labels).square()
        if variant == "original":
            return sq.sum(dim=1).sqrt().mean()
        pos_error = (sq * pos).sum(dim=1) / pos.sum(dim=1).clamp_min(1.0)
        neg_error = (sq * neg).sum(dim=1) / neg.sum(dim=1).clamp_min(1.0)
        active = (pos.sum(dim=1) > 0).to(sq.dtype) + (neg.sum(dim=1) > 0).to(sq.dtype)
        return ((pos_error + neg_error) / active.clamp_min(1.0)).mean()

    return (one(m_image) + one(m_text)) if variant == "original" else 0.5 * (one(m_image) + one(m_text))


def decision_uncertainty(membership: torch.Tensor, mode: str = "multilabel") -> torch.Tensor:


    if mode not in ("multilabel", "fume"):
        raise ValueError("mode must be multilabel or fume")
    if mode == "fume":
        if membership.shape[1] < 2:
            raise ValueError("FUME test credibility requires >= 2 classes")
        top2 = torch.topk(membership, k=2, dim=1).values
        max_other = top2[:, :1].expand_as(membership).clone()
        is_top = membership >= top2[:, :1]

        winner = membership.argmax(dim=1, keepdim=True)
        max_other.scatter_(1, winner, top2[:, 1:2])
        credibility = 0.5 * (membership + 1.0 - max_other)
    else:
        credibility = membership
    c = credibility.clamp(1e-7, 1.0 - 1e-7)
    entropy = -c * c.log() - (1.0 - c) * torch.log1p(-c)
    return (entropy.mean(dim=1) / torch.log(c.new_tensor(2.0))).clamp(0.0, 1.0)
