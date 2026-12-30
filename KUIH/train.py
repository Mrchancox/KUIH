from __future__ import annotations
import csv
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

import config as cfg
from KUIH import KUIH, ABLATIONS
from data_loader import load_inputs, training_loader
from training_core import completion_loss, joint_loss, gather_candidate_batch
from evaluation import evaluate_model

RATES = [0.0, 0.2, 0.5, 0.65, 0.8, 0.95]

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def round_half_up(x: float) -> int:

    if x < 0:
        raise ValueError("round_half_up requires a nonnegative value.")
    return int(math.floor(float(x) + 0.5))

def make_missing_types(n_train: int, rate: float, seed: int) -> np.ndarray:

    if rate not in RATES:
        raise ValueError(f"rate must be one of {RATES}; received {rate}.")
    rng = np.random.RandomState(seed + 9173)
    perm = rng.permutation(n_train)
    image_only_pool = perm[::2].copy()
    text_only_pool = perm[1::2].copy()
    rng.shuffle(image_only_pool)
    rng.shuffle(text_only_pool)
    n_missing = round_half_up(rate * n_train)

    if len(image_only_pool) >= len(text_only_pool):
        n_image_only = (n_missing + 1) // 2
    else:
        n_image_only = n_missing // 2
    n_image_only = min(n_image_only, len(image_only_pool))
    n_text_only = n_missing - n_image_only
    if n_text_only > len(text_only_pool):
        n_text_only = len(text_only_pool)
        n_image_only = n_missing - n_text_only
    types = np.zeros(n_train, dtype=np.int64)
    types[image_only_pool[:n_image_only]] = 1
    types[text_only_pool[:n_text_only]] = 2
    if int((types != 0).sum()) != n_missing:
        raise RuntimeError("Incorrect number of incomplete samples.")
    if abs(int((types == 1).sum()) - int((types == 2).sum())) > 1:
        raise RuntimeError("The two single-modality groups differ by more than one sample.")
    return types

def load_training_missing_types(path: Path | None, n_train: int, rate: float, seed: int) -> np.ndarray:
    if path is None:
        return make_missing_types(n_train, rate, seed)
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        loaded.close()
        raise ValueError("Training missing mask must be a single .npy vector")
    if loaded.shape != (n_train,) or loaded.dtype.kind not in "iu":
        raise ValueError(f"Training missing mask must be an integer vector of length {n_train}")
    if not np.isin(loaded, (0, 1, 2)).all():
        raise ValueError("Training missing mask must contain only 0, 1, or 2")
    if np.count_nonzero(loaded) != round_half_up(rate * n_train):
        raise ValueError("Training missing mask total differs from --rate")
    return loaded.astype(np.int64, copy=False)


def run_training():
    if cfg.HASH_BITS not in (16, 32, 64, 128):
        raise ValueError("Unsupported hash length.")
    if cfg.JOINT_EPOCHS < cfg.FIRST_EVAL_EPOCH or cfg.FIRST_EVAL_EPOCH < 1 or cfg.EVAL_EVERY < 1:
        raise ValueError("Invalid training or evaluation schedule.")
    if cfg.WARMUP_EPOCHS < 0 or cfg.BATCH_SIZE < 1 or cfg.EVAL_BATCH_SIZE < 1:
        raise ValueError("Invalid warmup or batch size.")
    set_seed(cfg.SEED)
    device = torch.device("cpu" if cfg.DEVICE.startswith("cuda") and not torch.cuda.is_available() else cfg.DEVICE)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    cache, candidates, split = load_inputs(cfg)
    h = cfg.PROFILE
    completion_mode, use_fmbum, use_contrastive = ABLATIONS[cfg.ABLATION]
    train_rows = split["train_idx"]
    missing_type = load_training_missing_types(cfg.TRAIN_MISSING_MASK, len(train_rows), cfg.MISSING_RATE, cfg.SEED)
    if completion_mode == "none":
        paired = missing_type == 0
        train_rows, missing_type = train_rows[paired], missing_type[paired]
        if len(train_rows) == 0:
            raise ValueError("No complete training pairs.")
    if completion_mode != "none" and cfg.WARMUP_EPOCHS and not np.any(missing_type == 0):
        raise ValueError("Warmup requires at least one complete training pair.")
    loader = training_loader(cache, candidates, train_rows, missing_type, cfg, device)
    text_bank = torch.from_numpy(candidates["text_concept_features"].astype(np.float32)).to(device)
    image_bank = torch.from_numpy(candidates["image_knowledge_features"].astype(np.float32)).to(device)
    model = KUIH(feature_dim=cfg.FEATURE_DIM, hidden_dim=cfg.HIDDEN_DIM, hash_bits=cfg.HASH_BITS,
                 dropout=cfg.DROPOUT, num_classes=int(cache["labels"].shape[1]),
                 fmbum_logit_scale=h["fmbum_logit_scale"], fmbum_seed=cfg.SEED, ablation=cfg.ABLATION).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=h["lr"], weight_decay=h["weight_decay"])
    weights = {
        "completion": h["weight_completion"] if completion_mode != "none" else 0.0,
        "hash": h["weight_hash"],
        "quantization": h["weight_quantization"],
        "contrastive": h["weight_contrastive"] if use_contrastive else 0.0,
        "contrastive_temperature": h["contrastive_temperature"],
        "contrastive_space": cfg.CONTRASTIVE_SPACE,
        "fmbum": h["weight_fmbum"] if use_fmbum else 0.0,
    }
    if any(weights[k] < 0 for k in ("completion", "hash", "quantization", "contrastive", "fmbum")):
        raise ValueError("Loss weights must be nonnegative.")
    rate = f"{cfg.MISSING_RATE:.2f}".rstrip("0").rstrip(".")
    if "." not in rate:
        rate += ".0"
    stem = f"{h['prefix']}{cfg.HASH_BITS}_{rate}"
    output = Path(cfg.OUTPUT_DIR) / cfg.DATASET / stem
    output.mkdir(parents=True, exist_ok=True)
    print(f"KUIH: {cfg.DATASET}, bits={cfg.HASH_BITS}, f={cfg.MISSING_RATE}, device={device}")
    history = []
    loss_names = ["total", "completion", "hash", "quantization", "fmbum", "contrastive"]

    def batch_inputs(batch):
        image, text, text_ids, image_ids, mt, labels = (
            x.to(device=device) for x in batch
        )
        tc, tm = gather_candidate_batch(text_ids, text_bank, h["text_topk"])
        ic, im = gather_candidate_batch(image_ids, image_bank, h["image_topk"])
        return image, text, tc, tm, ic, im, mt, labels

    def update_parameters(loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.GRADIENT_CLIP)
        optimizer.step()

    for epoch in range(1, cfg.WARMUP_EPOCHS + 1) if completion_mode != "none" else []:
        model.train()
        losses = []
        for batch in tqdm(loader, desc=f"Warmup {epoch}/{cfg.WARMUP_EPOCHS}"):
            image, text, tc, tm, ic, im, mt, _ = batch_inputs(batch)
            complete_mask = mt == 0
            if not bool(complete_mask.any()):
                continue
            pred_image = model.complete_image_from_text(text, tc, tm)
            pred_text = model.complete_text_from_image(image, ic, im)
            l_comp = completion_loss(pred_image, pred_text, image, text, complete_mask)
            loss = weights["completion"] * l_comp
            update_parameters(loss)
            losses.append(float(loss.detach().cpu()))
        history.append({"phase": "warmup", "epoch": epoch, "total": float(np.mean(losses)) if losses else None})
        print(f"Warmup {epoch}: loss={history[-1]['total']}")

    best_avg, best_epoch, best_state = -float("inf"), None, None
    for epoch in range(1, cfg.JOINT_EPOCHS + 1):
        model.train()
        loss_rows = []
        for batch in tqdm(loader, desc=f"Joint {epoch}/{cfg.JOINT_EPOCHS}"):
            image, text, tc, tm, ic, im, mt, labels = batch_inputs(batch)
            out = model(image, text, tc, tm, ic, im, mt)
            loss, parts = joint_loss(out, image, text, labels, mt, weights, cfg.FMBUM_VARIANT)
            update_parameters(loss)
            loss_rows.append([float(parts[k].cpu()) for k in loss_names])
        means = np.mean(loss_rows, axis=0)
        row = {"phase": "joint", "epoch": epoch, **dict(zip(loss_names, map(float, means)))}
        should_eval = epoch >= cfg.FIRST_EVAL_EPOCH and (
            (epoch - cfg.FIRST_EVAL_EPOCH) % cfg.EVAL_EVERY == 0 or epoch == cfg.JOINT_EPOCHS
        )
        if should_eval:
            scores = evaluate_model(model, cache, split, device, cfg.EVAL_BATCH_SIZE)
            row.update({k: scores[k] for k in ("map_i2t", "map_t2i", "avg_map")})
            if scores["avg_map"] > best_avg:
                best_avg, best_epoch = scores["avg_map"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(row)
        print(row)
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["phase", "epoch", *loss_names, "map_i2t", "map_t2i", "avg_map"])
            writer.writeheader()
            writer.writerows(history)

    if best_state is None:
        raise RuntimeError("No checkpoint was selected.")
    model.load_state_dict(best_state)
    final = evaluate_model(model, cache, split, device, cfg.EVAL_BATCH_SIZE)
    result = {"best_epoch": best_epoch, **{k: float(final[k]) for k in ("map_i2t", "map_t2i", "avg_map")}}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)
    return result


if __name__ == "__main__":
    run_training()
