import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Tuple
from config import Config

class CNNBackbone(nn.Module):
    """CNN backbone for image feature extraction"""
    
    def __init__(self, backbone_name='efficientnet_b0', pretrained=True, num_features=512):
        super(CNNBackbone, self).__init__()
        
        self.num_features = num_features
        
        if backbone_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            # Remove the classifier head
            self.backbone.classifier = nn.Identity()
            backbone_features = 1280
            
        elif backbone_name == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            # Remove the FC layer
            self.backbone.fc = nn.Identity()
            backbone_features = 2048
            
        elif backbone_name == 'densenet121':
            self.backbone = models.densenet121(pretrained=pretrained)
            # Remove the classifier
            self.backbone.classifier = nn.Identity()
            backbone_features = 1024
            
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        
        # Feature projection layer
        self.feature_projection = nn.Sequential(
            nn.Linear(backbone_features, num_features * 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(num_features * 2, num_features),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        # Flatten if needed
        if features.dim() > 2:
            features = features.view(features.size(0), -1)
        projected_features = self.feature_projection(features)
        return projected_features

class DemographicMLP(nn.Module):
    """MLP for processing demographic/clinical data"""
    
    def __init__(self, input_dim=5, hidden_dims=[64, 32], output_dim=32):
        super(DemographicMLP, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.ReLU())
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.mlp(x)

class AttentionFusion(nn.Module):
    """Attention mechanism for fusing image and demographic features"""
    
    def __init__(self, image_dim=512, demo_dim=32, fusion_dim=256):
        super(AttentionFusion, self).__init__()
        
        self.image_attention = nn.Sequential(
            nn.Linear(image_dim, fusion_dim),
            nn.Tanh(),
            nn.Linear(fusion_dim, 1)
        )
        
        self.demo_attention = nn.Sequential(
            nn.Linear(demo_dim, fusion_dim),
            nn.Tanh(),
            nn.Linear(fusion_dim, 1)
        )
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(image_dim + demo_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
    def forward(self, image_features, demo_features):
        # Calculate attention weights
        img_attention = torch.sigmoid(self.image_attention(image_features))
        demo_attention = torch.sigmoid(self.demo_attention(demo_features))
        
        # Apply attention
        weighted_img = image_features * img_attention
        weighted_demo = demo_features * demo_attention
        
        # Concatenate and fuse
        combined = torch.cat([weighted_img, weighted_demo], dim=1)
        fused_features = self.fusion_layer(combined)
        
        return fused_features, img_attention, demo_attention

class MoyamoyaClassifier(nn.Module):
    """Multi-modal neural network for Moyamoya Disease classification"""
    
    def __init__(self, 
                 backbone_name='efficientnet_b0',
                 pretrained=True,
                 image_features=512,
                 demo_input_dim=5,
                 demo_hidden_dims=[64, 32],
                 demo_output_dim=32,
                 fusion_dim=256,
                 num_classes=2):
        
        super(MoyamoyaClassifier, self).__init__()
        
        # Image feature extractor
        self.image_encoder = CNNBackbone(
            backbone_name=backbone_name,
            pretrained=pretrained,
            num_features=image_features
        )
        
        # Demographic feature processor
        self.demo_encoder = DemographicMLP(
            input_dim=demo_input_dim,
            hidden_dims=demo_hidden_dims,
            output_dim=demo_output_dim
        )
        
        # Attention fusion module
        self.fusion = AttentionFusion(
            image_dim=image_features,
            demo_dim=demo_output_dim,
            fusion_dim=fusion_dim
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(fusion_dim // 2, fusion_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim // 4, num_classes)
        )
        
        # For gradient analysis
        self.image_features = None
        self.demo_features = None
        self.fused_features = None
        
    def forward(self, image, demographic):
        # Extract features
        image_features = self.image_encoder(image)
        demo_features = self.demo_encoder(demographic)
        
        # Store for analysis
        self.image_features = image_features
        self.demo_features = demo_features
        
        # Fuse features with attention
        fused_features, img_attention, demo_attention = self.fusion(
            image_features, demo_features
        )
        
        self.fused_features = fused_features
        
        # Final classification
        logits = self.classifier(fused_features)
        
        return {
            'logits': logits,
            'image_features': image_features,
            'demo_features': demo_features,
            'fused_features': fused_features,
            'image_attention': img_attention,
            'demo_attention': demo_attention
        }
    
    def get_attention_weights(self):
        """Get attention weights for interpretability"""
        return {
            'image_attention': self.fusion.image_attention,
            'demo_attention': self.fusion.demo_attention
        }

class EnsembleModel(nn.Module):
    """Ensemble of multiple models for improved performance"""
    
    def __init__(self, models_config):
        super(EnsembleModel, self).__init__()
        
        self.models = nn.ModuleList()
        for config in models_config:
            model = MoyamoyaClassifier(**config)
            self.models.append(model)
    
    def forward(self, image, demographic):
        outputs = []
        
        for model in self.models:
            output = model(image, demographic)
            outputs.append(output['logits'])
        
        # Average predictions
        ensemble_logits = torch.stack(outputs).mean(dim=0)
        
        return {'logits': ensemble_logits}

def count_parameters(model):
    """Count the number of trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Test the model
if __name__ == "__main__":
    # Create model
    model = MoyamoyaClassifier()
    
    # Test with dummy data
    batch_size = 4
    dummy_image = torch.randn(batch_size, 3, *Config.IMAGE_SIZE)
    dummy_demo = torch.randn(batch_size, 5)
    
    # Forward pass
    output = model(dummy_image, dummy_demo)
    
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Image features shape: {output['image_features'].shape}")
    print(f"Demo features shape: {output['demo_features'].shape}")
    print(f"Fused features shape: {output['fused_features'].shape}")
    print(f"Image attention shape: {output['image_attention'].shape}")
    print(f"Demo attention shape: {output['demo_attention'].shape}")
    print("Model test successful!")
