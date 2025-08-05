import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Dict, Any
from config import Config

class MRIDataset(Dataset):
    """Custom dataset class for MRI images with multi-modal data"""
    
    def __init__(self, dataframe, transform=None, is_training=True):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.is_training = is_training
        
        # Demographic features for multi-modal learning
        self.demographic_features = [
            'age_normalized', 'gender', 'hypertension', 
            'stroke_history', 'family_history'
        ]
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        
        # Load image
        image = self._load_image(row['image_path'])
        
        # Apply transforms
        if self.transform:
            if isinstance(self.transform, A.Compose):
                # Albumentations transform
                transformed = self.transform(image=image)
                image = transformed['image']
            else:
                # PyTorch transform
                image = self.transform(image)
        
        # Get demographic data
        demographic_data = torch.FloatTensor([
            row[feat] for feat in self.demographic_features
        ])
        
        # Get label
        label = torch.LongTensor([row['label']])[0]
        
        return {
            'image': image,
            'demographic': demographic_data,
            'label': label,
            'image_path': row['image_path']
        }
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess image"""
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize to target size
            image = cv2.resize(image, Config.IMAGE_SIZE)
            
            return image
            
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return black image as fallback
            return np.zeros((*Config.IMAGE_SIZE, 3), dtype=np.uint8)

def get_transforms(is_training: bool = True) -> A.Compose:
    """Get data augmentation transforms"""
    
    if is_training:
        transform = A.Compose([
            # Spatial transforms
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.Rotate(limit=15, p=0.5),
            A.RandomResizedCrop(
                height=Config.IMAGE_SIZE[0], 
                width=Config.IMAGE_SIZE[1], 
                scale=(0.8, 1.0), 
                ratio=(0.75, 1.33),
                p=0.5
            ),
            
            # Intensity transforms
            A.RandomBrightnessContrast(
                brightness_limit=0.2, 
                contrast_limit=0.2, 
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10, 
                sat_shift_limit=20, 
                val_shift_limit=20, 
                p=0.3
            ),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            
            # Noise and blur
            A.OneOf([
                A.GaussNoise(var_limit=(10, 50), p=1.0),
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.MotionBlur(blur_limit=3, p=1.0),
            ], p=0.3),
            
            # Medical image specific augmentations
            A.ElasticTransform(
                alpha=1, 
                sigma=50, 
                alpha_affine=50, 
                p=0.2
            ),
            A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.2),
            
            # Normalization and tensor conversion
            A.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet means
                std=[0.229, 0.224, 0.225]    # ImageNet stds
            ),
            ToTensorV2()
        ])
    else:
        transform = A.Compose([
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    return transform

class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def get_class_weights(labels) -> torch.Tensor:
    """Calculate class weights for imbalanced dataset"""
    from sklearn.utils.class_weight import compute_class_weight
    
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(labels),
        y=labels
    )
    
    return torch.FloatTensor(class_weights).to(Config.DEVICE)

# Test the dataset
if __name__ == "__main__":
    import pandas as pd
    from data_loader import load_and_prepare_data
    
    # Load data
    df = load_and_prepare_data()
    
    # Create dataset
    transform = get_transforms(is_training=True)
    dataset = MRIDataset(df, transform=transform)
    
    # Test loading
    sample = dataset[0]
    print(f"Image shape: {sample['image'].shape}")
    print(f"Demographic shape: {sample['demographic'].shape}")
    print(f"Label: {sample['label']}")
    print(f"Demographic features: {sample['demographic']}")
    print("Dataset created successfully!")
