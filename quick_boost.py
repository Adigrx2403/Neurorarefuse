# 🚀 Quick Accuracy Boost - Immediate Improvement

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm import tqdm
import json

from config import Config
from model import MoyamoyaClassifier

class QuickImprovedDataset(torch.utils.data.Dataset):
    def __init__(self, df, is_training=True):
        self.df = df.reset_index(drop=True)
        self.is_training = is_training
        
        # Simplified but effective augmentation
        if is_training:
            self.transform = A.Compose([
                A.Resize(224, 224),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.Rotate(limit=10, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.6),
                A.GaussNoise(var_limit=(10, 30), p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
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
            
            demographics = torch.FloatTensor([
                row['age_normalized'], row['gender'], row['hypertension'],
                row['stroke_history'], row['family_history']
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

def quick_train():
    print("⚡ QUICK ACCURACY BOOST TRAINING")
    print("=" * 50)
    
    config = Config()
    device = torch.device(config.DEVICE)
    
    # Create output directory
    os.makedirs('outputs/quick_improved', exist_ok=True)
    
    # Load dataset
    print("📂 Loading dataset...")
    df = pd.read_csv('outputs/dataset_metadata.csv')
    
    # Use larger sample for better training
    sample_size = min(1500, len(df))
    df_sample = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    
    print(f"✅ Using {len(df_sample)} samples for quick training")
    print(f"📊 Distribution: {df_sample['label'].value_counts().to_dict()}")
    
    # Train-validation split
    train_df, val_df = train_test_split(
        df_sample, test_size=0.25, random_state=42, stratify=df_sample['label']
    )
    
    print(f"📊 Train: {len(train_df)}, Val: {len(val_df)}")
    
    # Create datasets
    train_dataset = QuickImprovedDataset(train_df, is_training=True)
    val_dataset = QuickImprovedDataset(val_df, is_training=False)
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    
    # Load existing model and fine-tune it
    print("🔄 Loading existing model for fine-tuning...")
    model = MoyamoyaClassifier(
        backbone_name='efficientnet_b0',
        demo_input_dim=5,
        num_classes=2
    ).to(device)
    
    # Load pre-trained weights if available
    if os.path.exists('outputs/models/ultra_simple_model.pth'):
        checkpoint = torch.load('outputs/models/ultra_simple_model.pth', map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ Loaded existing model weights for fine-tuning")
    
    # Calculate class weights
    class_counts = train_df['label'].value_counts().sort_index()
    total_samples = len(train_df)
    class_weights = torch.FloatTensor([
        total_samples / (2 * class_counts[0]),
        total_samples / (2 * class_counts[1])
    ]).to(device)
    
    print(f"⚖️  Class weights: {class_weights.cpu().numpy()}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Use different learning rates for different parts
    backbone_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-5},  # Very low LR for pre-trained
        {'params': other_params, 'lr': 3e-4}     # Higher LR for classifier
    ], weight_decay=1e-4)
    
    # Training loop
    epochs = 8  # Quick training
    best_val_acc = 0
    history = {'train_acc': [], 'val_acc': [], 'val_f1': [], 'val_auc': []}
    
    print(f"\n🎯 Quick Training: {epochs} epochs")
    
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
        
        # Training
        model.train()
        train_correct = 0
        train_total = 0
        train_loss = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            images = batch['image'].to(device)
            demographics = batch['demographics'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(images, demographics)
            loss = criterion(outputs['logits'], labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs['logits'], 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            acc = 100 * train_correct / train_total
            pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{acc:.1f}%'})
        
        train_acc = 100 * train_correct / train_total
        
        # Validation
        model.eval()
        val_preds = []
        val_labels = []
        val_probs = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                images = batch['image'].to(device)
                demographics = batch['demographics'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(images, demographics)
                probs = torch.softmax(outputs['logits'], dim=1)
                _, predicted = torch.max(outputs['logits'], 1)
                
                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
                val_probs.extend(probs[:, 1].cpu().numpy())
        
        # Calculate metrics
        val_acc = accuracy_score(val_labels, val_preds) * 100
        val_f1 = f1_score(val_labels, val_preds, average='weighted') * 100
        
        try:
            val_auc = roc_auc_score(val_labels, val_probs) * 100
        except:
            val_auc = 50.0
        
        # Record history
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)
        
        print(f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, F1: {val_f1:.2f}%, AUC: {val_auc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            best_metrics = {
                'epoch': epoch + 1,
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'val_f1': val_f1,
                'val_auc': val_auc
            }
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'metrics': best_metrics,
                'class_weights': class_weights
            }, 'outputs/quick_improved/quick_improved_model.pth')
            
            print(f"💾 New best model saved! Val Acc: {val_acc:.2f}%")
    
    print(f"\n🎉 QUICK TRAINING COMPLETED!")
    print(f"🏆 Best validation accuracy: {best_val_acc:.2f}%")
    print(f"📈 Improvement: {best_val_acc:.1f}% vs 72.0% original")
    
    # Update main model if better
    if best_val_acc > 72:
        import shutil
        shutil.copy(
            'outputs/quick_improved/quick_improved_model.pth',
            'outputs/models/ultra_simple_model.pth'
        )
        print(f"🔄 Updated main model with quick improved version!")
        
        # Save improvement summary
        improvement_summary = {
            'original_accuracy': 72.0,
            'improved_accuracy': best_val_acc,
            'improvement': best_val_acc - 72.0,
            'best_metrics': best_metrics,
            'training_method': 'Quick Fine-tuning',
            'epochs': epochs,
            'samples_used': len(df_sample)
        }
        
        with open('outputs/quick_improved/improvement_summary.json', 'w') as f:
            json.dump(improvement_summary, f, indent=2)
    
    return best_val_acc, best_metrics

if __name__ == "__main__":
    quick_train()
