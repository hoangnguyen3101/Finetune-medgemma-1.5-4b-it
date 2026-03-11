import os

# Set Hugging Face Token (Default provided in notebook, better passed as env var, but keeping it for now)
# HF_TOKEN = os.environ.get("HF_TOKEN", "")
# os.environ["HF_TOKEN"] = HF_TOKEN
# export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
# Model configuration
MODEL_ID = "google/medgemma-1.5-4b-it"

# Dataset configuration
DATASET_PATH = "/home/hoangnv/AICD_HA/Medgemma/NCT-CRC-HE-100K"
TRAIN_SIZE = 9000
VALIDATION_SIZE = 1000

TEST_DATASET_PATH = "./CRC-VAL-HE-7K"
TEST_DATASET_URL = "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip"

# Training hyperparameters
NUM_TRAIN_EPOCHS = 1
LEARNING_RATE = 2e-4
PER_DEVICE_TRAIN_BATCH_SIZE = 4
PER_DEVICE_EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
MAX_GRAD_NORM = 0.3
WARMUP_RATIO = 0.03
OUTPUT_DIR = "/home/hoangnv/AICD_HA/Medgemma/checkpoints/medgemma-1.5-4b-it-sft-lora-crc100k"
MERGED_MODEL_DIR = "/home/hoangnv/AICD_HA/Medgemma/checkpoints/medgemma-1.5-4b-it-merged"

# Tissue Classes for Classification
TISSUE_CLASSES = [
    "A: adipose",
    "B: background",
    "C: debris",
    "D: lymphocytes",
    "E: mucus",
    "F: smooth muscle",
    "G: normal colon mucosa",
    "H: cancer-associated stroma",
    "I: colorectal adenocarcinoma epithelium"
]

options = "\n".join(TISSUE_CLASSES)
PROMPT = f"What is the most likely tissue type shown in the histopathology image?\n{options}"
