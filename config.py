import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import random
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

class Config:
    """Configuration class for the Moyamoya Disease detection system"""
    
    # Paths
    DATA_ROOT = r"c:\Users\singh\OneDrive\Desktop\Neurorarefuse"
    OUTPUT_DIR = os.path.join(DATA_ROOT, "outputs")
    MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
    PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
    
    # Data categories
    POSITIVE_CLASS = "Moyamoya Disease with Intraventricular Hemorrhage"
    NEGATIVE_CLASSES = [
        "Magnetic Resonance (MR) Brain",
        "Magnetic Resonance (MR) Spine", 
        "Myositis Ossificans Progressiva",
        "Optic Glioma"
    ]
    
    # Model parameters
    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 50
    PATIENCE = 10
    
    # Cross-validation
    N_FOLDS = 5
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Augmentation parameters
    AUGMENT_PROB = 0.5

# Create output directories
for dir_path in [Config.OUTPUT_DIR, Config.MODEL_DIR, Config.PLOTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

print(f"Using device: {Config.DEVICE}")
print(f"Output directory: {Config.OUTPUT_DIR}")
