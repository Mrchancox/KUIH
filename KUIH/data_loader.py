from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

def read_npz(path, keys):
    try:
        with np.load(Path(path), allow_pickle=False) as source:
            return {key: source[key] for key in keys}
    except (OSError, KeyError, ValueError):
        raise RuntimeError("Required NPZ input is missing, unreadable, or lacks required fields.") from None


def load_inputs(cfg):
    cache = read_npz(cfg.FEATURE_CACHE, ("image_features", "text_features", "labels", "sample_ids", "split_group"))
    candidates = read_npz(cfg.CANDIDATE_CACHE, ("sample_ids", "text_candidate_ids", "image_candidate_ids", "text_concept_features", "image_knowledge_features"))
    split = read_npz(cfg.SPLIT_FILE, ("train_idx", "query_idx", "retrieval_idx"))
    n = len(cache["sample_ids"])
    if not np.array_equal(cache["sample_ids"], candidates["sample_ids"]):
        raise ValueError("Feature and knowledge sample IDs do not match.")
    if len(np.unique(cache["sample_ids"])) != n:
        raise ValueError("Duplicate sample IDs.")
    if any(cache[key].shape != (n, cfg.FEATURE_DIM) for key in ("image_features", "text_features")):
        raise ValueError("Invalid feature dimensions.")
    if cache["labels"].ndim != 2 or len(cache["labels"]) != n or np.any(cache["labels"].sum(axis=1) == 0):
        raise ValueError("Invalid labels.")
    for ids_key, bank_key, topk in (
        ("text_candidate_ids", "text_concept_features", cfg.PROFILE["text_topk"]),
        ("image_candidate_ids", "image_knowledge_features", cfg.PROFILE["image_topk"]),
    ):
        ids, bank = candidates[ids_key], candidates[bank_key]
        if ids.ndim != 2 or ids.shape[0] != n or ids.dtype.kind not in "iu" or not 1 <= topk <= ids.shape[1]:
            raise ValueError("Invalid candidate indices or candidate count.")
        if bank.ndim != 2 or bank.shape[1] != cfg.FEATURE_DIM or len(bank) == 0:
            raise ValueError("Invalid knowledge feature bank.")
        if np.any(ids >= len(bank)):
            raise ValueError("Candidate index out of range.")
    for key, indices in split.items():
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or len(np.unique(indices)) != len(indices):
            raise ValueError("Invalid split indices.")
        if np.any(indices < 0) or np.any(indices >= n):
            raise ValueError("Split index out of range.")
        split[key] = indices.astype(np.int64, copy=False)
    train, query, retrieval = (split[k] for k in ("train_idx", "query_idx", "retrieval_idx"))
    if len(train) != cfg.TRAIN_SIZE or len(query) != cfg.PROFILE["query_size"] or len(query) + len(retrieval) != n:
        raise ValueError("Split size differs from configuration.")
    if np.intersect1d(query, retrieval).size or not np.isin(train, retrieval).all():
        raise ValueError("Invalid train/query/retrieval partition.")
    if cfg.DATASET == "coco" and (not np.all(cache["split_group"][query] == 1) or not np.all(cache["split_group"][retrieval] == 0)):
        raise ValueError("COCO split is inconsistent with its train and validation groups.")
    return cache, candidates, split


def training_loader(cache, candidates, train_rows, missing_type, cfg, device):
    tensors = [
        torch.from_numpy(cache["image_features"][train_rows].astype(np.float32)),
        torch.from_numpy(cache["text_features"][train_rows].astype(np.float32)),
        torch.from_numpy(candidates["text_candidate_ids"][train_rows].astype(np.int64)),
        torch.from_numpy(candidates["image_candidate_ids"][train_rows].astype(np.int64)),
        torch.from_numpy(missing_type.astype(np.int64)),
        torch.from_numpy(cache["labels"][train_rows].astype(np.float32)),
    ]
    return DataLoader(TensorDataset(*tensors), batch_size=cfg.BATCH_SIZE, shuffle=True,
                      num_workers=cfg.NUM_WORKERS, pin_memory=device.type == "cuda", drop_last=False)
