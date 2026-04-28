import os
import torch_directml

DATA_DIR      = "data/plantvillage dataset/color"
MODEL_DIR     = "models"
LOG_DIR       = "logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

IMAGE_SIZE    = 224
BATCH_SIZE    = 8
NUM_EPOCHS    = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-5
NUM_WORKERS   = 0

NUM_CLASSES   = 38
VAL_SPLIT     = 0.15
TEST_SPLIT    = 0.10
SEED          = 42
DEVICE        = torch_directml.device()import os
import torch

DATA_DIR      = "data/plantvillage dataset/color"
MODEL_DIR     = "models"
LOG_DIR       = "logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

IMAGE_SIZE    = 224
BATCH_SIZE    = 8
NUM_EPOCHS    = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-5
NUM_WORKERS   = 0

NUM_CLASSES   = 38
VAL_SPLIT     = 0.15
TEST_SPLIT    = 0.10
SEED          = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")