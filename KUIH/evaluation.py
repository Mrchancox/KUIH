from __future__ import annotations
import numpy as np
import torch
from KUIH import KUIH

def binary_sign(x: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(x) >= 0, 1.0, -1.0).astype(np.float32)

def map_all(query_code: np.ndarray, retrieval_code: np.ndarray,
            query_labels: np.ndarray, retrieval_labels: np.ndarray,
            query_batch_size: int = 64) -> float:

    qcode = np.asarray(query_code, dtype=np.float32)
    dcode = np.asarray(retrieval_code, dtype=np.float32)
    qlabels = np.asarray(query_labels, dtype=np.float32)
    dlabels = np.asarray(retrieval_labels, dtype=np.float32)
    if qcode.ndim != 2 or dcode.ndim != 2 or qcode.shape[1] != dcode.shape[1]:
        raise ValueError("Query/retrieval hash matrices have incompatible shapes.")
    if qlabels.ndim != 2 or dlabels.ndim != 2 or qlabels.shape[0] != qcode.shape[0] or dlabels.shape[0] != dcode.shape[0]:
        raise ValueError("Hash-code rows and label rows are not aligned.")
    if qlabels.shape[1] != dlabels.shape[1]:
        raise ValueError("Query and retrieval label dimensions differ.")
    if np.any(qlabels.sum(axis=1) == 0):
        raise ValueError("Query contains all-zero labels; check dataset filtering.")
    if np.any(dlabels.sum(axis=1) == 0):
        raise ValueError("Retrieval contains all-zero labels; check dataset filtering.")

    aps = []
    db_count = dcode.shape[0]
    positions = np.arange(1, db_count + 1, dtype=np.float64)
    for start in range(0, qcode.shape[0], query_batch_size):
        end = min(start + query_batch_size, qcode.shape[0])
        scores = qcode[start:end] @ dcode.T
        relevance = (qlabels[start:end] @ dlabels.T) > 0

        order = np.argsort(-scores, axis=1, kind="stable")
        for row in range(end - start):
            rel = relevance[row, order[row]].astype(np.float64)
            n_rel = int(rel.sum())
            if n_rel == 0:
                raise RuntimeError("A query has no relevant retrieval items; mAP is undefined.")
            precision = np.cumsum(rel) / positions
            aps.append(float((precision * rel).sum() / n_rel))
    if not aps:
        raise RuntimeError("The query set is empty; mAP is undefined.")
    return float(np.mean(aps))

def evaluate_i2t_t2i(image_query_code, image_retrieval_code, text_query_code,
                     text_retrieval_code, query_labels, retrieval_labels) -> dict:
    i2t = map_all(image_query_code, text_retrieval_code, query_labels, retrieval_labels)
    t2i = map_all(text_query_code, image_retrieval_code, query_labels, retrieval_labels)
    return {"map_i2t": i2t, "map_t2i": t2i, "avg_map": (i2t + t2i) / 2.0}


def encode_indices(model: KUIH, cache: dict, indices: np.ndarray, device: torch.device, batch_size: int):
    model.eval()
    image_codes, text_codes = [], []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            image = torch.from_numpy(cache["image_features"][idx]).to(device=device, dtype=torch.float32)
            text = torch.from_numpy(cache["text_features"][idx]).to(device=device, dtype=torch.float32)
            hi, ht = model.encode_hash(image, text)
            image_codes.append(binary_sign(hi.cpu().numpy()))
            text_codes.append(binary_sign(ht.cpu().numpy()))
    return np.concatenate(image_codes, axis=0), np.concatenate(text_codes, axis=0)

def evaluate_model(model: KUIH, cache: dict, split: dict, device: torch.device,
                   batch_size: int, return_codes: bool = False) -> dict:

    q_idx, r_idx = split["query_idx"], split["retrieval_idx"]
    iq, tq = encode_indices(model, cache, q_idx, device, batch_size)
    ir, tr = encode_indices(model, cache, r_idx, device, batch_size)
    qy, ry = cache["labels"][q_idx].astype(np.float32), cache["labels"][r_idx].astype(np.float32)
    metrics = evaluate_i2t_t2i(iq, ir, tq, tr, qy, ry)

    if "map_i2t" not in metrics or "map_t2i" not in metrics:
        raise RuntimeError("raw hash evaluator did not return map_i2t/map_t2i")
    metrics["hash_map_i2t"] = metrics["map_i2t"]
    metrics["hash_map_t2i"] = metrics["map_t2i"]
    metrics["hash_avg_map"] = metrics["avg_map"]
    if return_codes:
        metrics.update({
            "image_query_code": iq, "image_retrieval_code": ir,
            "text_query_code": tq, "text_retrieval_code": tr,
            "query_labels": qy, "retrieval_labels": ry,
        })
    return metrics
