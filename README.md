## 1. Data

KUIH uses precomputed 512-dimensional CLIP ViT-B/32 features and WordNet knowledge features. The experiments in the paper use MSCOCO 2017 and NUSWIDE (21 classes).

Three NPZ files are required for each dataset:

| File | Required arrays |
| --- | --- |
| `<dataset>_clip.npz` | `image_features`, `text_features`, `labels`, `sample_ids`, `split_group` |
| `<dataset>_k12.npz` | `sample_ids`, `text_candidate_ids`, `image_candidate_ids`, `text_concept_features`, `image_knowledge_features` |
| Split NPZ | `train_idx`, `query_idx`, `retrieval_idx` |

Image and text features must have shape `(N, 512)`, and labels must be multi-hot vectors. Candidate IDs index the corresponding 512-dimensional knowledge feature banks; padded candidates use `-1`. Sample IDs and their order must match across the feature and knowledge files. The query and retrieval sets must be disjoint, and the training set must be a subset of the retrieval set. For MSCOCO, `split_group=1` denotes validation samples and `split_group=0` denotes training samples.

Place the files under the directory containing `train.py`:

```text
data/
  mscoco/
    mscoco_clip.npz
    mscoco_k12.npz
  nuswide/
    nuswide_clip.npz
    nuswide_k12.npz
  splits/
    coco_seed2025_q4952_t10000.npz
    nuswide_seed2025_q2000_t10000.npz
```

The data files are not included in this repository. The training code reads prepared features and knowledge caches directly.

## 2. Environment

- Python 3.12 (recommended)
- PyTorch >= 2.0
- NumPy, tqdm, NLTK
- A CUDA-enabled GPU is recommended; CPU execution is also supported.

From the repository root, install the dependencies:

```bash
cd KUIH
python -m pip install -r requirements.txt
```

## 3. Running

Edit `config.py` to set the dataset (`coco` or `nuswide`), data paths, hash length, missing rate, batch size, device, and other hyperparameters. Dataset-specific hyperparameters are defined in `DATASET_PROFILES`.

Run from the directory containing `train.py`:

```bash
python train.py
```

The program performs KGMC warmup, joint KUIH training, and full-gallery I2T/T2I mAP evaluation. Training history and the best retrieval scores are written to `results/`.
