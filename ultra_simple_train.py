# 🚀 Ultra-Simple Training Script for Moyamoya Disease Detection

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import json

from config import Config
from model import MoyamoyaClassifier

class UltraSimpleDataset(Dataset):
    def __init__(self, df, is_training=True):
        self.df = df.reset_index(drop=True)
        self.is_training = is_training
        
        # Minimal transforms
        if is_training:
            self.transform = A.Compose([
                A.Resize(224, 224),
                A.HorizontalFlip(p=0.5),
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

def train_simple():
    print("🚀 ULTRA-SIMPLE TRAINING PIPELINE")
    print("=" * 50)
    
    config = Config()
    device = torch.device(config.DEVICE)
    
    # Load data
    print("📂 Loading dataset...")
    df = pd.read_csv('outputs/dataset_metadata.csv')
    print(f"✅ Loaded {len(df)} samples")
    
    # Quick split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    # Small datasets for quick testing
    train_dataset = UltraSimpleDataset(train_df.head(100), is_training=True)  # Just 100 samples
    val_dataset = UltraSimpleDataset(val_df.head(50), is_training=False)     # Just 50 samples
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    print(f"📊 Training on {len(train_dataset)} samples")
    print(f"📊 Validating on {len(val_dataset)} samples")
    
    # Create model
    print("🧠 Creating model...")
    model = MoyamoyaClassifier(
        backbone_name='efficientnet_b0',
        demo_input_dim=5,
        num_classes=2
    ).to(device)
    
    # Simple loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop (just 3 epochs for quick test)
    print("\n🏋️ Starting training (3 epochs)...")
    
    for epoch in range(3):
        print(f"\nEpoch {epoch + 1}/3")
        print("-" * 20)
        
        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for i, batch in enumerate(train_loader):
            images = batch['image'].to(device)
            demographics = batch['demographics'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(images, demographics)
            loss = criterion(outputs['logits'], labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs['logits'].data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if (i + 1) % 5 == 0:
                print(f"  Batch {i+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        train_acc = 100 * train_correct / train_total
        print(f"Train Accuracy: {train_acc:.2f}%")
        
        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                demographics = batch['demographics'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(images, demographics)
                _, predicted = torch.max(outputs['logits'].data, 1)
                
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_acc = 100 * val_correct / val_total
        val_f1 = f1_score(all_labels, all_preds, average='weighted') * 100
        
        print(f"Val Accuracy: {val_acc:.2f}%, Val F1: {val_f1:.2f}%")
    
    # Save model
    os.makedirs('outputs/models', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': 3,
        'metrics': {
            'val_accuracy': val_acc,
            'val_f1': val_f1
        }
    }, 'outputs/models/ultra_simple_model.pth')
    
    print("\n" + "=" * 50)
    print("🎉 ULTRA-SIMPLE TRAINING COMPLETED!")
    print("=" * 50)
    print(f"📈 Final Validation Accuracy: {val_acc:.2f}%")
    print(f"📈 Final Validation F1-Score: {val_f1:.2f}%")
    print(f"💾 Model saved to: outputs/models/ultra_simple_model.pth")
    
    # Test API deployment
    print("\n📋 NEXT STEPS:")
    print("1. Test the API: python ultra_simple_api.py")
    print("2. Make predictions on new images")
    print("3. Scale up training with more data if results look good")

if __name__ == "__main__":
    train_simple()
