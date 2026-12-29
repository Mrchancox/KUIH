from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from FMBUM import FMBUM, decision_uncertainty
from KGMC import CandidateKnowledgeFusion, KGMC, VisibleOnlyCompletion


ABLATIONS = {
    "full": ("knowledge", True, True),
    "no_kg": ("visible", True, True),
    "no_kgmc": ("none", True, True),
    "no_fmbum": ("knowledge", False, True),
    "no_cl": ("knowledge", True, False),
    "no_kg_no_fmbum": ("visible", False, True),
    "no_kgmc_no_fmbum": ("none", False, True),
}


class KUIH(nn.Module):

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 256,
                 hash_bits: int = 16, dropout: float = 0.1,
                 num_classes: int = 24, fmbum_logit_scale: float = 8.0,
                 fmbum_seed: int = 2025, ablation: str = "full"):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.hash_bits = hash_bits
        self.completion_mode, use_fmbum, _ = ABLATIONS[ablation]
        if self.completion_mode == "knowledge":
            self.text_candidate_fusion = CandidateKnowledgeFusion(feature_dim, hidden_dim, dropout)
            self.image_candidate_fusion = CandidateKnowledgeFusion(feature_dim, hidden_dim, dropout)
            self.complete_image = KGMC(feature_dim, feature_dim, dropout)
            self.complete_text = KGMC(feature_dim, feature_dim, dropout)
        elif self.completion_mode == "visible":
            self.complete_image = VisibleOnlyCompletion(feature_dim, feature_dim, dropout)
            self.complete_text = VisibleOnlyCompletion(feature_dim, feature_dim, dropout)

        self.image_projection = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.text_projection = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.image_hash = nn.Linear(hidden_dim, hash_bits)
        self.text_hash = nn.Linear(hidden_dim, hash_bits)

        self.fmbum_head = (
            FMBUM(hidden_dim, num_classes, fmbum_logit_scale, fmbum_seed)
            if use_fmbum else None
        )

    def complete_image_from_text(self, text: torch.Tensor,
                                 knowledge_candidates: torch.Tensor | None,
                                 candidate_mask: torch.Tensor | None) -> torch.Tensor:
        if self.completion_mode == "visible":
            return self.complete_image(text)
        knowledge, _ = self.text_candidate_fusion(text, knowledge_candidates, candidate_mask)
        return self.complete_image(text, knowledge)

    def complete_text_from_image(self, image: torch.Tensor,
                                 knowledge_candidates: torch.Tensor | None,
                                 candidate_mask: torch.Tensor | None) -> torch.Tensor:
        if self.completion_mode == "visible":
            return self.complete_text(image)
        knowledge, _ = self.image_candidate_fusion(image, knowledge_candidates, candidate_mask)
        return self.complete_text(image, knowledge)

    def encode_hash(self, image: torch.Tensor, text: torch.Tensor):

        u_image = self.image_projection(image)
        u_text = self.text_projection(text)
        return torch.tanh(self.image_hash(u_image)), torch.tanh(self.text_hash(u_text))

    def encode_hash_and_uncertainty(self, image: torch.Tensor, text: torch.Tensor,
                                    uncertainty_mode: str = "multilabel"):


        if self.fmbum_head is None:
            raise ValueError("The selected ablation has no FMBUM uncertainty head")
        ui = self.image_projection(image)
        ut = self.text_projection(text)
        hi = torch.tanh(self.image_hash(ui))
        ht = torch.tanh(self.text_hash(ut))
        uvi = decision_uncertainty(self.fmbum_head(ui), mode=uncertainty_mode)
        uti = decision_uncertainty(self.fmbum_head(ut), mode=uncertainty_mode)
        return hi, ht, uvi, uti

    def forward(self, image: torch.Tensor, text: torch.Tensor,
                knowledge_text_candidates: torch.Tensor | None, knowledge_text_mask: torch.Tensor | None,
                knowledge_image_candidates: torch.Tensor | None, knowledge_image_mask: torch.Tensor | None,
                missing_type: torch.Tensor, compute_fmbum: bool = True) -> dict:


        if missing_type.ndim != 1 or missing_type.shape[0] != image.shape[0]:
            raise ValueError("missing_type shape mismatch")
        if not bool(((missing_type >= 0) & (missing_type <= 2)).all()):
            raise ValueError("missing_type must be in {0,1,2}")
        completion = {}
        if self.completion_mode == "none":
            if bool((missing_type != 0).any()):
                raise ValueError("Completion ablations require observed pairs")
            image_filled, text_filled = image, text
        else:
            has_image = missing_type != 2
            has_text = missing_type != 1
            image_visible = torch.where(has_image[:, None], image, torch.zeros_like(image))
            text_visible = torch.where(has_text[:, None], text, torch.zeros_like(text))
            if self.completion_mode == "knowledge":
                knowledge_text_mask = knowledge_text_mask & has_text[:, None]
                knowledge_image_mask = knowledge_image_mask & has_image[:, None]
            pred_image = self.complete_image_from_text(text_visible, knowledge_text_candidates, knowledge_text_mask)
            pred_text = self.complete_text_from_image(image_visible, knowledge_image_candidates, knowledge_image_mask)
            image_filled = torch.where(has_image[:, None], image_visible, pred_image)
            text_filled = torch.where(has_text[:, None], text_visible, pred_text)
            completion = {"pred_image": pred_image, "pred_text": pred_text}
        u_image = self.image_projection(image_filled)
        u_text = self.text_projection(text_filled)
        result = {
            **completion,
            "image_filled": image_filled,
            "text_filled": text_filled,
            "u_image": u_image,
            "u_text": u_text,
            "h_image": torch.tanh(self.image_hash(u_image)),
            "h_text": torch.tanh(self.text_hash(u_text)),
        }
        if compute_fmbum and self.fmbum_head is not None:
            result["m_image"] = self.fmbum_head(u_image)
            result["m_text"] = self.fmbum_head(u_text)
        return result
