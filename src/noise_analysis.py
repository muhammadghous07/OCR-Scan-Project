# noise_analysis.py
import cv2
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

class NoiseAnalyzer:
    def __init__(self):
        print("🔍 MEDICAL IMAGE NOISE ANALYSIS")
        
    def analyze_image_quality(self, img_path):
        """Analyze image quality and noise levels."""
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Calculate quality metrics
        metrics = {
            'image': os.path.basename(img_path),
            'resolution': f"{img.shape[1]}x{img.shape[0]}",
            'brightness': np.mean(gray),
            'contrast': np.std(gray),
            'sharpness': self.calculate_sharpness(gray),
            'noise_level': self.calculate_noise(gray),
            'blur_level': self.calculate_blur(gray)
        }
        
        return metrics
    
    def calculate_sharpness(self, gray):
        """Calculate image sharpness using Laplacian variance."""
        return cv2.Laplacian(gray, cv2.CV_64F).var()
    
    def calculate_noise(self, gray):
        """Estimate noise level using median absolute deviation."""
        median = np.median(gray)
        mad = np.median(np.abs(gray - median))
        return mad
    
    def calculate_blur(self, gray):
        """Calculate blur using FFT."""
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
        return np.mean(magnitude_spectrum)
    
    def analyze_dataset(self, dataset_path):
        """Analyze all images in dataset."""
        image_files = list(Path(dataset_path).rglob('*.jpg')) + list(Path(dataset_path).rglob('*.png'))
        
        print(f"🔍 Analyzing {len(image_files)} images for noise and quality...")
        
        results = []
        for img_path in image_files:
            metrics = self.analyze_image_quality(img_path)
            if metrics:
                results.append(metrics)
        
        # Save analysis
        df = pd.DataFrame(results)
        df.to_csv('results/noise_analysis.csv', index=False)
        
        # Generate report
        self.generate_noise_report(df)
        
        return df
    
    def generate_noise_report(self, df):
        """Generate noise analysis report."""
        print("\n📊 NOISE ANALYSIS REPORT:")
        print(f"   Total Images: {len(df)}")
        print(f"   Average Brightness: {df['brightness'].mean():.1f}")
        print(f"   Average Contrast: {df['contrast'].mean():.1f}")
        print(f"   Average Sharpness: {df['sharpness'].mean():.1f}")
        print(f"   Average Noise: {df['noise_level'].mean():.1f}")
        
        # Categorize image quality
        good_quality = len(df[df['sharpness'] > 100])
        print(f"   Good Quality Images: {good_quality}/{len(df)}")

# Run noise analysis
if __name__ == "__main__":
    analyzer = NoiseAnalyzer()
    analyzer.analyze_dataset("data/bajaj_reports")