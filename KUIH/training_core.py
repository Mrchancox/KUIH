from __future__ import annotations
import torch
import torch.nn.functional as F
from hash_losses import pairwise_hash_loss, bidirectional_multilabel_contrastive_loss
from FMBUM import fmbum_loss

def completion_loss(pred_image, pred_text, target_image, target_text, complete_mask):
    if not bool(complete_mask.any()):
        return target_image.new_zeros(())
    pi, pt = pred_image[complete_mask], pred_text[complete_mask]
    gi, gt = target_image[complete_mask], target_text[complete_mask]
    cos_i = 1.0 - F.cosine_similarity(pi, gi, dim=-1).mean()
    cos_t = 1.0 - F.cosine_similarity(pt, gt, dim=-1).mean()
    mse = F.mse_loss(pi, gi) + F.mse_loss(pt, gt)
    return cos_i + cos_t + 0.1 * mse

def joint_loss(out: dict, image: torch.Tensor, text: torch.Tensor,
               labels: torch.Tensor, missing_type: torch.Tensor,
               weights: dict, fmbum_variant: str = "original") -> tuple[torch.Tensor, dict]:


    zero = image.new_zeros(())
    l_comp = zero
    if "pred_image" in out:
        l_comp = completion_loss(out["pred_image"], out["pred_text"], image, text, missing_type == 0)
    l_hash = pairwise_hash_loss(out, labels)
    l_quant = 0.5 * (
        ((out["h_image"].abs() - 1.0) ** 2).mean()
        + ((out["h_text"].abs() - 1.0) ** 2).mean()
    )
    l_fmbum = zero
    if "m_image" in out:
        l_fmbum = fmbum_loss(out["m_image"], out["m_text"], labels, variant=fmbum_variant)
    l_con = zero
    if weights["contrastive"] > 0:
        l_con = bidirectional_multilabel_contrastive_loss(
            out, labels, temperature=weights["contrastive_temperature"],
            space=weights["contrastive_space"]
        )
    total = (weights["completion"] * l_comp
             + weights["hash"] * l_hash
             + weights["quantization"] * l_quant
             + weights["fmbum"] * l_fmbum
             + weights["contrastive"] * l_con)
    return total, {
        "total": total.detach(), "completion": l_comp.detach(),
        "hash": l_hash.detach(), "quantization": l_quant.detach(),
        "fmbum": l_fmbum.detach(), "contrastive": l_con.detach(),
    }

def gather_candidate_batch(candidate_ids: torch.Tensor, feature_bank: torch.Tensor | None, topk: int):

    if feature_bank is None:
        return None, None
    ids = candidate_ids[:, :topk].long()
    mask = ids >= 0
    safe_ids = ids.clamp_min(0)
    candidates = feature_bank[safe_ids]
    return candidates, mask
