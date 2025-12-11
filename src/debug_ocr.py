import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from paddleocr import PaddleOCR

# Enable GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

class DebugOCR:
    def __init__(self):
        print("🔍 DEBUG OCR - SEE WHAT'S ACTUALLY DETECTED")
        print("=" * 50)
        
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            use_gpu=True,
            drop_score=0.1,  # Very low threshold to see everything
            show_log=False
        )
    
    def debug_single_image(self, image_name):
        """Debug a single image to see all detected text."""
        img_path = f"data/bajaj_reports/{image_name}"
        
        print(f"\n🔍 DEBUGGING: {image_name}")
        print("=" * 40)
        
        img = cv2.imread(img_path)
        if img is None:
            print("❌ Cannot read image")
            return
        
        # Try different preprocessing
        preprocess_methods = [
            ('Original', img),
            ('Grayscale', cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)),
            ('Resized', cv2.resize(img, (800, 600)) if img.shape[1] > 800 else img)
        ]
        
        for method_name, processed_img in preprocess_methods:
            print(f"\n🛠️  Method: {method_name}")
            
            # Ensure 3-channel for PaddleOCR
            if len(processed_img.shape) == 2:
                rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2BGR)
            else:
                rgb_img = processed_img
            
            try:
                result = self.ocr.ocr(rgb_img, cls=True)
                
                if result and result[0]:
                    print(f"   📦 Detected {len(result[0])} text boxes:")
                    
                    for i, line in enumerate(result[0]):
                        text = line[1][0].strip()
                        confidence = float(line[1][1])
                        
                        # Character analysis
                        alpha = sum(1 for c in text if c.isalpha())
                        digit = sum(1 for c in text if c.isdigit())
                        space = sum(1 for c in text if c.isspace())
                        special = len(text) - alpha - digit - space
                        
                        print(f"      {i+1:2d}. '{text:20}' | Conf: {confidence:.3f} | "
                              f"Alpha: {alpha}, Digit: {digit}, Space: {space}, Special: {special}")
                
                else:
                    print("   ❌ No text detected")
                    
            except Exception as e:
                print(f"   💥 Error: {e}")
    
    def debug_multiple_images(self, image_list):
        """Debug multiple images."""
        for image_name in image_list:
            self.debug_single_image(image_name)

def main_debug():
    """Main debug function."""
    debugger = DebugOCR()
    
    # Debug specific images that should have text
    images_to_debug = ['10.jpg', '100.jpg', '101.jpg', '102.jpg', '105.jpg']
    
    print("🚀 Starting OCR Debug Session...")
    print("This will show ALL detected text, even garbage!")
    print("We'll see what's actually being detected by PaddleOCR.\n")
    
    debugger.debug_multiple_images(images_to_debug)
    
    print(f"\n📋 DEBUG SUMMARY:")
    print("Look at the output above to see:")
    print("1. How many text boxes are detected")
    print("2. What text is actually recognized")
    print("3. Confidence scores")
    print("4. Character composition (Alpha, Digit, Space, Special)")
    print("\nThis will help us understand why text validation is failing.")

if __name__ == "__main__":
    main_debug()