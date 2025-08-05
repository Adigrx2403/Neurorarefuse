import os
import pandas as pd
import numpy as np
from PIL import Image
import cv2
from typing import List, Tuple, Dict
from config import Config
from tqdm import tqdm

class DataLoader:
    """Class for loading and organizing the MRI dataset"""
    
    def __init__(self):
        self.config = Config()
        self.data_info = []
        
    def scan_dataset(self) -> pd.DataFrame:
        """Scan the dataset and create a metadata DataFrame"""
        print("Scanning dataset...")
        
        data_rows = []
        
        # Process positive class (Moyamoya Disease)
        positive_dir = os.path.join(self.config.DATA_ROOT, self.config.POSITIVE_CLASS)
        if os.path.exists(positive_dir):
            for filename in tqdm(os.listdir(positive_dir), desc="Processing Moyamoya cases"):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    file_path = os.path.join(positive_dir, filename)
                    data_rows.append({
                        'image_path': file_path,
                        'filename': filename,
                        'category': self.config.POSITIVE_CLASS,
                        'label': 1,  # Positive class
                        'patient_id': self._extract_patient_id(filename)
                    })
        
        # Process negative classes
        for neg_class in self.config.NEGATIVE_CLASSES:
            neg_dir = os.path.join(self.config.DATA_ROOT, neg_class)
            if os.path.exists(neg_dir):
                for filename in tqdm(os.listdir(neg_dir), desc=f"Processing {neg_class}"):
                    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        file_path = os.path.join(neg_dir, filename)
                        data_rows.append({
                            'image_path': file_path,
                            'filename': filename,
                            'category': neg_class,
                            'label': 0,  # Negative class
                            'patient_id': self._extract_patient_id(filename)
                        })
        
        df = pd.DataFrame(data_rows)
        
        # Add synthetic demographic data for multi-modal learning
        df = self._add_synthetic_demographics(df)
        
        print(f"\nDataset Summary:")
        print(f"Total images: {len(df)}")
        print(f"Positive cases (Moyamoya): {len(df[df['label'] == 1])}")
        print(f"Negative cases: {len(df[df['label'] == 0])}")
        print(f"\nClass distribution:")
        print(df['category'].value_counts())
        
        return df
    
    def _extract_patient_id(self, filename: str) -> str:
        """Extract patient ID from filename"""
        # Extract number from filename (e.g., "Moyamoya_Disease_001.jpg" -> "001")
        import re
        match = re.search(r'(\d+)', filename)
        return match.group(1) if match else "unknown"
    
    def _add_synthetic_demographics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add synthetic demographic data for multi-modal learning"""
        np.random.seed(42)
        
        n_samples = len(df)
        
        # Generate realistic demographic data
        # Age: Moyamoya typically affects children and adults (bimodal distribution)
        ages = []
        for _, row in df.iterrows():
            if row['label'] == 1:  # Moyamoya cases
                # Bimodal distribution: pediatric (5-15) and adult (30-50)
                if np.random.random() < 0.4:
                    age = np.random.normal(10, 3)  # Pediatric peak
                else:
                    age = np.random.normal(40, 8)  # Adult peak
            else:  # Control cases
                age = np.random.normal(35, 15)  # General population
            
            ages.append(max(5, min(80, int(age))))  # Clamp between 5-80
        
        # Gender (0: Male, 1: Female)
        # Moyamoya is more common in females
        genders = []
        for _, row in df.iterrows():
            if row['label'] == 1:  # Moyamoya cases
                gender = np.random.choice([0, 1], p=[0.3, 0.7])  # 70% female
            else:  # Control cases
                gender = np.random.choice([0, 1], p=[0.5, 0.5])  # 50-50
            genders.append(gender)
        
        # Hypertension (more common in Moyamoya)
        hypertension = []
        for _, row in df.iterrows():
            if row['label'] == 1:  # Moyamoya cases
                htn = np.random.choice([0, 1], p=[0.4, 0.6])  # 60% with hypertension
            else:  # Control cases
                htn = np.random.choice([0, 1], p=[0.8, 0.2])  # 20% with hypertension
            hypertension.append(htn)
        
        # Previous stroke history
        stroke_history = []
        for _, row in df.iterrows():
            if row['label'] == 1:  # Moyamoya cases
                stroke = np.random.choice([0, 1], p=[0.3, 0.7])  # 70% with stroke history
            else:  # Control cases
                stroke = np.random.choice([0, 1], p=[0.9, 0.1])  # 10% with stroke history
            stroke_history.append(stroke)
        
        # Family history of cerebrovascular disease
        family_history = []
        for _, row in df.iterrows():
            if row['label'] == 1:  # Moyamoya cases
                fh = np.random.choice([0, 1], p=[0.5, 0.5])  # 50% with family history
            else:  # Control cases
                fh = np.random.choice([0, 1], p=[0.85, 0.15])  # 15% with family history
            family_history.append(fh)
        
        # Add demographic features to dataframe
        df['age'] = ages
        df['gender'] = genders
        df['hypertension'] = hypertension
        df['stroke_history'] = stroke_history
        df['family_history'] = family_history
        
        # Normalize age for neural network
        df['age_normalized'] = (df['age'] - df['age'].mean()) / df['age'].std()
        
        return df
    
    def check_image_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check image quality and filter out corrupted images"""
        print("Checking image quality...")
        
        valid_indices = []
        image_stats = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Validating images"):
            try:
                # Try to load image
                img = Image.open(row['image_path'])
                img_array = np.array(img)
                
                # Check if image is valid
                if img_array.shape[0] > 50 and img_array.shape[1] > 50:  # Minimum size
                    valid_indices.append(idx)
                    
                    # Collect image statistics
                    if len(img_array.shape) == 3:
                        channels = img_array.shape[2]
                    else:
                        channels = 1
                    
                    image_stats.append({
                        'width': img_array.shape[1],
                        'height': img_array.shape[0],
                        'channels': channels,
                        'mean_intensity': np.mean(img_array),
                        'std_intensity': np.std(img_array)
                    })
                    
            except Exception as e:
                print(f"Corrupted image: {row['image_path']} - {e}")
                continue
        
        # Filter dataframe to keep only valid images
        df_clean = df.loc[valid_indices].reset_index(drop=True)
        
        # Add image statistics
        stats_df = pd.DataFrame(image_stats)
        df_clean = pd.concat([df_clean, stats_df], axis=1)
        
        print(f"Valid images: {len(df_clean)} / {len(df)}")
        
        return df_clean

def load_and_prepare_data():
    """Main function to load and prepare the dataset"""
    loader = DataLoader()
    
    # Scan dataset
    df = loader.scan_dataset()
    
    # Check image quality
    df_clean = loader.check_image_quality(df)
    
    # Save metadata
    metadata_path = os.path.join(Config.OUTPUT_DIR, "dataset_metadata.csv")
    df_clean.to_csv(metadata_path, index=False)
    print(f"Metadata saved to: {metadata_path}")
    
    return df_clean

if __name__ == "__main__":
    df = load_and_prepare_data()
