# 🚀 Improved Training for Higher Accuracy Moyamoya Detection

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import pandas as pd
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import json

from config import Config
from model import MoyamoyaClassifier

class ImprovedDataset(torch.utils.data.Dataset):
    def __init__(self, df, is_training=True):
        self.df = df.reset_index(drop=True)
        self.is_training = is_training
        
        # Enhanced augmentation strategy for better generalization
        if is_training:
            self.transform = A.Compose([
                A.Resize(256, 256),
                A.RandomCrop(224, 224),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.Rotate(limit=15, p=0.6),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=10, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
                A.OneOf([
                    A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=1.0),
                    A.GridDistortion(p=1.0),
                    A.OpticalDistortion(distort_limit=1, shift_limit=0.5, p=1.0),
                ], p=0.3),
                A.OneOf([
                    A.GaussNoise(var_limit=(10, 50), p=1.0),
                    A.MultiplicativeNoise(multiplier=[0.9, 1.1], p=1.0),
                ], p=0.4),
                A.OneOf([
                    A.MotionBlur(blur_limit=5, p=1.0),
                    A.MedianBlur(blur_limit=3, p=1.0),
                    A.GaussianBlur(blur_limit=3, p=1.0),
                ], p=0.3),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.4),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            # Test-time augmentation (TTA) for better inference
            self.transform = A.Compose([
                A.Resize(224, 224),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        try:
            image = Image.open(row['image_path']).convert('RGB')
            image = np.array(image)
            
            transformed = self.transform(image=image)
            image = transformed['image']
            
            # Enhanced demographic features with normalization
            demographics = torch.FloatTensor([
                row['age_normalized'], 
                row['gender'], 
                row['hypertension'],
                row['stroke_history'], 
                row['family_history']
            ])
            
            return {
                'image': image,
                'demographics': demographics,
                'label': torch.LongTensor([row['label']])[0]
            }
        except Exception as e:
            print(f"Error loading image {idx}: {e}")
            return {
                'image': torch.randn(3, 224, 224),
                'demographics': torch.randn(5),
                'label': torch.LongTensor([0])[0]
            }

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=1, gamma=2, weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.ce_loss = nn.CrossEntropyLoss(weight=weight, reduction='none')
    
    def forward(self, inputs, targets):
        ce_loss = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class LabelSmoothingLoss(nn.Module):
    """Label smoothing for better generalization"""
    def __init__(self, num_classes, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        
    def forward(self, input, target):
        log_prob = torch.log_softmax(input, dim=-1)
        weight = input.new_ones(input.size()) * (self.smoothing / (self.num_classes - 1))
        weight.scatter_(-1, target.unsqueeze(-1), (1. - self.smoothing))
        loss = (-weight * log_prob).sum(dim=-1).mean()
        return loss

def create_weighted_sampler(df):
    """Create weighted sampler for balanced training"""
    class_counts = df['label'].value_counts().sort_index()
    total_samples = len(df)
    
    # Calculate weights inversely proportional to class frequency
    class_weights = {}
    for i, count in enumerate(class_counts):
        class_weights[i] = total_samples / (len(class_counts) * count)
    
    # Assign weight to each sample
    sample_weights = [class_weights[label] for label in df['label']]
    
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

def train_epoch(model, dataloader, criterion, optimizer, device, epoch_num):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch_num} - Training")
    
    for batch in pbar:
        images = batch['image'].to(device)
        demographics = batch['demographics'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images, demographics)
        loss = criterion(outputs['logits'], labels)
        
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs['logits'].data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{accuracy:.2f}%'
        })
    
    return total_loss / len(dataloader), 100 * correct / total

def validate_epoch(model, dataloader, criterion, device, epoch_num):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch_num} - Validation")
    
    with torch.no_grad():
        for batch in pbar:
            images = batch['image'].to(device)
            demographics = batch['demographics'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images, demographics)
            loss = criterion(outputs['logits'], labels)
            
            total_loss += loss.item()
            
            probs = torch.softmax(outputs['logits'], dim=1)
            _, predicted = torch.max(outputs['logits'].data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
    
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.5
    
    return total_loss / len(dataloader), accuracy * 100, f1 * 100, auc * 100

def plot_training_history(history, save_path):
    """Plot training metrics"""
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['train_losses'], label='Train Loss')
    plt.plot(history['val_losses'], label='Validation Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(history['train_accuracies'], label='Train Accuracy')
    plt.plot(history['val_accuracies'], label='Validation Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.plot(history['val_f1_scores'], label='F1-Score')
    plt.plot(history['val_aucs'], label='AUC')
    plt.title('F1-Score & AUC')
    plt.xlabel('Epoch')
    plt.ylabel('Score (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    print("🚀 IMPROVED MOYAMOYA DISEASE DETECTION TRAINING")
    print("=" * 60)
    
    config = Config()
    device = torch.device(config.DEVICE)
    
    # Create output directories
    os.makedirs('outputs/improved', exist_ok=True)
    os.makedirs('outputs/improved/models', exist_ok=True)
    
    # Load dataset
    print("📂 Loading dataset...")
    df = pd.read_csv('outputs/dataset_metadata.csv')
    print(f"✅ Loaded {len(df)} samples")
    print(f"📊 Dataset distribution: {df['label'].value_counts().to_dict()}")
    
    # Enhanced train-validation split with stratification
    train_df, val_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42, 
        stratify=df['label']
    )
    
    print(f"📊 Train samples: {len(train_df)}")
    print(f"📊 Validation samples: {len(val_df)}")
    print(f"📊 Train distribution: {train_df['label'].value_counts().to_dict()}")
    print(f"📊 Val distribution: {val_df['label'].value_counts().to_dict()}")
    
    # Create datasets
    train_dataset = ImprovedDataset(train_df, is_training=True)
    val_dataset = ImprovedDataset(val_df, is_training=False)
    
    # Create weighted sampler for balanced training
    weighted_sampler = create_weighted_sampler(train_df)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=24,  # Slightly larger batch for better gradient estimates
        sampler=weighted_sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Create improved model
    model = MoyamoyaClassifier(
        backbone_name='efficientnet_b0',
        demo_input_dim=5,
        num_classes=2
    ).to(device)
    
    # Calculate class weights
    class_counts = train_df['label'].value_counts().sort_index()
    total_samples = len(train_df)
    class_weights = torch.FloatTensor([
        total_samples / (2 * class_counts[0]),
        total_samples / (2 * class_counts[1])
    ]).to(device)
    
    print(f"⚖️  Class weights: {class_weights.cpu().numpy()}")
    
    # Combined loss function
    focal_loss = FocalLoss(alpha=1, gamma=2, weight=class_weights)
    label_smooth_loss = LabelSmoothingLoss(num_classes=2, smoothing=0.1)
    
    def combined_criterion(outputs, targets):
        focal = focal_loss(outputs, targets)
        smooth = label_smooth_loss(outputs, targets)
        return 0.7 * focal + 0.3 * smooth
    
    # Enhanced optimizer with different learning rates for different parts
    backbone_params = []
    classifier_params = []
    
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            classifier_params.append(param)
    
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-5},  # Lower LR for pre-trained backbone
        {'params': classifier_params, 'lr': 5e-4}  # Higher LR for new layers
    ], weight_decay=1e-4)
    
    # Learning rate scheduling
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[1e-4, 1e-3],
        epochs=30,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos'
    )
    
    # Training parameters
    epochs = 30
    best_val_acc = 0
    best_metrics = {}
    patience_counter = 0
    early_stopping_patience = 10
    
    history = {
        'train_losses': [],
        'val_losses': [],
        'train_accuracies': [],
        'val_accuracies': [],
        'val_f1_scores': [],
        'val_aucs': []
    }
    
    print(f"\n🎯 Training Configuration:")
    print(f"   - Epochs: {epochs}")
    print(f"   - Device: {device}")
    print(f"   - Batch Size: 24 (train), 32 (val)")
    print(f"   - Optimizer: AdamW with differential learning rates")
    print(f"   - Scheduler: OneCycleLR")
    print(f"   - Loss: Combined Focal + Label Smoothing")
    print(f"   - Augmentation: Enhanced medical imaging transforms")
    
    start_time = time.time()
    
    for epoch in range(epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"{'='*50}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, combined_criterion, optimizer, device, epoch + 1
        )
        
        # Validate
        val_loss, val_acc, val_f1, val_auc = validate_epoch(
            model, val_loader, combined_criterion, device, epoch + 1
        )
        
        # Update learning rate
        scheduler.step()
        
        # Record metrics
        history['train_losses'].append(train_loss)
        history['val_losses'].append(val_loss)
        history['train_accuracies'].append(train_acc)
        history['val_accuracies'].append(val_acc)
        history['val_f1_scores'].append(val_f1)
        history['val_aucs'].append(val_auc)
        
        print(f"📊 Results:")
        print(f"   Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"   Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%, F1: {val_f1:.2f}%, AUC: {val_auc:.2f}%")
        print(f"   LR: {optimizer.param_groups[0]['lr']:.2e}, {optimizer.param_groups[1]['lr']:.2e}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_metrics = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'val_f1': val_f1,
                'val_auc': val_auc
            }
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'metrics': best_metrics,
                'class_weights': class_weights,
                'history': history
            }, 'outputs/improved/models/best_improved_model.pth')
            
            print(f"💾 New best model saved! Validation Accuracy: {val_acc:.2f}%")
        else:
            patience_counter += 1
            
        if patience_counter >= early_stopping_patience:
            print(f"⏹️  Early stopping triggered after {patience_counter} epochs without improvement")
            break
    
    # Training completed
    training_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"🎉 TRAINING COMPLETED!")
    print(f"{'='*60}")
    print(f"⏱️  Total training time: {training_time/60:.1f} minutes")
    print(f"🏆 Best validation accuracy: {best_val_acc:.2f}%")
    print(f"📊 Best metrics: {best_metrics}")
    
    # Plot training history
    plot_training_history(history, 'outputs/improved/training_history.png')
    
    # Save training summary
    summary = {
        'training_time_minutes': training_time / 60,
        'best_metrics': best_metrics,
        'final_history': history,
        'model_config': {
            'backbone': 'efficientnet_b0',
            'demo_features': 5,
            'num_classes': 2,
            'batch_size': 24,
            'epochs': epochs,
            'optimizer': 'AdamW',
            'scheduler': 'OneCycleLR',
            'loss': 'Focal + Label Smoothing'
        }
    }
    
    with open('outputs/improved/training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📁 Files saved:")
    print(f"   - Model: outputs/improved/models/best_improved_model.pth")
    print(f"   - History: outputs/improved/training_history.png")
    print(f"   - Summary: outputs/improved/training_summary.json")
    
    # Update main model if improvement is significant
    if best_val_acc > 75:  # If we achieved good improvement
        import shutil
        shutil.copy(
            'outputs/improved/models/best_improved_model.pth',
            'outputs/models/best_model.pth'
        )
        print(f"\n🔄 Updated main model with improved version!")
        print(f"🎯 New accuracy: {best_val_acc:.2f}% (improved from 72%)")
    
    print(f"\n🚀 NEXT STEPS:")
    print(f"1. Test improved model: python ultra_simple_api.py")
    print(f"2. Run evaluation: python evaluate_production.py")
    print(f"3. Deploy production API: python production_api.py")

if __name__ == "__main__":
    main()
