from pathlib import Path

DATASET = "coco"
HASH_BITS = 128
MISSING_RATE = 0.95
SEED = 2025
BATCH_SIZE = 128
WARMUP_EPOCHS = 100
TRAIN_SIZE = 10000
FEATURE_DIM = 512
HIDDEN_DIM = 256
DROPOUT = 0.1
EVAL_BATCH_SIZE = 128
FIRST_EVAL_EPOCH = 70
EVAL_EVERY = 20
NUM_WORKERS = 0
GRADIENT_CLIP = 5.0
DEVICE = "cuda:0"
FMBUM_VARIANT = "original"
CONTRASTIVE_SPACE = "hash"
ABLATION = "full"

DATA_DIR = Path("data")
OUTPUT_DIR = Path("results")
TRAIN_MISSING_MASK = None

DATASET_PROFILES = {'flickr': {'stem': 'mirflickr',
            'prefix': 'M',
            'query_size': 2000,
            'joint_epochs': 150,
            'contrastive_temperature': 0.30492891204563827,
            'fmbum_logit_scale': 1.5878309697690578,
            'image_topk': 10,
            'lr': 2.2741350291114188e-05,
            'text_topk': 6,
            'weight_completion': 0.037188081062971,
            'weight_contrastive': 0.0017126626405908237,
            'weight_decay': 0.0003,
            'weight_fmbum': 1.7976601003499282,
            'weight_hash': 1.4846636573217251,
            'weight_quantization': 0.009333089022804282},
 'coco': {'stem': 'mscoco',
          'prefix': 'C',
          'query_size': 4952,
          'joint_epochs': 300,
          'contrastive_temperature': 0.31449232943998,
          'fmbum_logit_scale': 12.042796217490617,
          'image_topk': 10,
          'lr': 0.0002388438970604935,
          'text_topk': 12,
          'weight_completion': 0.4187992551532214,
          'weight_contrastive': 0.12584099904156895,
          'weight_decay': 1e-05,
          'weight_fmbum': 0.04980190432354579,
          'weight_hash': 0.5861710364264163,
          'weight_quantization': 0.1556719130802271},
 'nuswide': {'stem': 'nuswide',
             'prefix': 'N',
             'query_size': 2000,
             'joint_epochs': 150,
             'contrastive_temperature': 0.2411095443165705,
             'fmbum_logit_scale': 1.246145944077575,
             'image_topk': 4,
             'lr': 3.3246318852580826e-05,
             'text_topk': 8,
             'weight_completion': 0.01516973965186428,
             'weight_contrastive': 0.15117983649716607,
             'weight_decay': 1e-05,
             'weight_fmbum': 1.8224689475342621,
             'weight_hash': 0.9882221836038927,
             'weight_quantization': 0.007181688413772584}}

PROFILE = DATASET_PROFILES[DATASET].copy()
FEATURE_CACHE = DATA_DIR / PROFILE["stem"] / (PROFILE["stem"] + "_clip.npz")
CANDIDATE_CACHE = DATA_DIR / PROFILE["stem"] / (PROFILE["stem"] + "_k12.npz")
SPLIT_FILE = DATA_DIR / "splits" / f"{DATASET}_seed{SEED}_q{PROFILE['query_size']}_t{TRAIN_SIZE}.npz"
JOINT_EPOCHS = PROFILE["joint_epochs"]
