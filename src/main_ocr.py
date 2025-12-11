# main_ocr.py
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from paddleocr import PaddleOCR
import time
import logging

# GPU Configuration
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
logging.disable(logging.CRITICAL)

class HybridOCREngine:
    def __init__(self):
        print("🚀 HYBRID OCR ENGINE (GPU + CPU OPTIMIZED)")
        print("=" * 60)
        
        # Initialize both engines
        self.ocr_cpu = None
        self.ocr_gpu = None
        self.gpu_available = False
        
        # Initialize CPU (always works)
        try:
            self.ocr_cpu = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=False,
                drop_score=0.4,
                det_db_thresh=0.4,
                show_log=False
            )
            print("✅ CPU OCR Engine Ready")
        except Exception as e:
            print(f"❌ CPU OCR failed: {e}")
            return
        
        # Try GPU with optimized settings
        try:
            self.ocr_gpu = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=True,
                gpu_mem=1500,
                drop_score=0.6,  # Higher threshold for GPU
                det_db_thresh=0.6,
                det_db_box_thresh=0.7,
                rec_batch_num=2,
                det_limit_side_len=1600,
                show_log=False,
                precision='fp16'
            )
            self.gpu_available = True
            print("✅ GPU OCR Engine Ready")
        except Exception as e:
            print(f"⚠️  GPU OCR failed: {e}")
        
        print(f"🎯 Mode: {'HYBRID' if self.gpu_available else 'CPU-ONLY'}")
        os.makedirs('results', exist_ok=True)
    
    def smart_ocr_detection(self, image, technique_name):
        """Smart OCR that uses GPU when reliable, CPU as fallback."""
        start_time = time.time()
        
        # Try GPU first if available
        if self.gpu_available:
            try:
                gpu_result = self.ocr_gpu.ocr(image, cls=True)
                gpu_texts = self.extract_valid_texts(gpu_result, 'GPU')
                
                # Check if GPU output is reliable
                if gpu_texts and not self.is_garbage_output(gpu_texts):
                    processing_time = time.time() - start_time
                    return {
                        'texts': gpu_texts,
                        'engine': 'GPU',
                        'time': processing_time,
                        'technique': technique_name
                    }
            except Exception as e:
                print(f"   ⚠️  GPU failed: {str(e)[:30]}")
        
        # Use CPU as fallback
        cpu_result = self.ocr_cpu.ocr(image, cls=True)
        cpu_texts = self.extract_valid_texts(cpu_result, 'CPU')
        processing_time = time.time() - start_time
        
        return {
            'texts': cpu_texts,
            'engine': 'CPU',
            'time': processing_time,
            'technique': technique_name
        }
    
    def is_garbage_output(self, texts):
        """Check if GPU output contains garbage."""
        garbage_patterns = [
            'Li(B_|8Ur', ']z6Sp/If', 'Fc"<Yv2Ol', "'A^{7Tq",
            '5Ro.He$>[', 'rpnmihnefx', 'GFDk0?>?>', 'PNm%Rzq?'
        ]
        
        for text_item in texts:
            text = text_item['text']
            if any(pattern in text for pattern in garbage_patterns):
                return True
        return False
    
    def extract_valid_texts(self, result, engine_type):
        """Extract valid medical texts from OCR result."""
        if not result or not result[0]:
            return []
        
        valid_texts = []
        for line in result[0]:
            text = line[1][0].strip()
            confidence = float(line[1][1])
            
            # Normalize confidence for GPU anomalies
            if engine_type == 'GPU' and confidence > 100:
                confidence = min(0.9, confidence / 200.0)
            
            # Medical text validation
            if (len(text) >= 2 and 
                confidence > 0.4 and
                self.is_medical_text(text)):
                
                valid_texts.append({
                    'text': text,
                    'confidence': confidence,
                    'engine': engine_type
                })
        
        return valid_texts
    
    def is_medical_text(self, text):
        """Check if text contains medical content."""
        medical_keywords = [
            'dr', 'doctor', 'patient', 'hospital', 'clinic', 'medical',
            'medicine', 'prescription', 'dose', 'mg', 'ml', 'tablet',
            'report', 'test', 'lab', 'blood', 'pressure', 'heart',
            'rate', 'bp', 'name', 'age', 'date', 'weight', 'height',
            'bajaj', 'insurance', 'policy', 'claim', 'health'
        ]
        
        text_lower = text.lower()
        return any(keyword in text_lower for keyword in medical_keywords)
    
    def preprocess_image(self, img):
        """Fast preprocessing for medical documents."""
        if img is None:
            return []
        
        h, w = img.shape[:2]
        
        # Resize if too large
        if max(w, h) > 1600:
            scale = 1600 / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), cv2.INTER_CUBIC)
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        techniques = []
        
        # Fast preprocessing techniques
        techniques.append(('original', gray))
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        techniques.append(('clahe', clahe.apply(gray)))
        
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        techniques.append(('threshold', thresh))
        
        return techniques
    
    def process_batch_images(self, image_paths, batch_size=20):
        """Process images in batches for efficiency."""
        print(f"📁 Processing {len(image_paths)} images in batches of {batch_size}")
        
        all_results = []
        engine_stats = {'GPU': 0, 'CPU': 0}
        
        for batch_idx in range(0, len(image_paths), batch_size):
            batch_files = image_paths[batch_idx:batch_idx + batch_size]
            print(f"\n🔄 Batch {batch_idx//batch_size + 1}/{(len(image_paths)-1)//batch_size + 1}")
            
            for img_path in batch_files:
                print(f"   📄 {os.path.basename(img_path)}")
                
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                techniques = self.preprocess_image(img)
                image_results = []
                
                for tech_name, processed_img in techniques:
                    if len(processed_img.shape) == 2:
                        rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2BGR)
                    else:
                        rgb_img = processed_img
                    
                    result = self.smart_ocr_detection(rgb_img, tech_name)
                    engine_stats[result['engine']] += 1
                    image_results.append(result)
                
                # Save results for this image
                if any(len(result['texts']) > 0 for result in image_results):
                    all_results.append({
                        'image': os.path.basename(img_path),
                        'results': image_results,
                        'total_texts': sum(len(r['texts']) for r in image_results)
                    })
        
        print(f"\n🔧 Engine Usage: GPU={engine_stats['GPU']}, CPU={engine_stats['CPU']}")
        return all_results

# Main execution for Week 1
def main_week1():
    processor = HybridOCREngine()
    
    # Get all 129 images
    dataset_path = "data/bajaj_reports"
    all_images = list(Path(dataset_path).rglob('*.jpg')) + list(Path(dataset_path).rglob('*.png'))
    
    print(f"🎯 Starting Week 1: Processing {len(all_images)} medical reports")
    
    # Process in batches for efficiency
    results = processor.process_batch_images(all_images, batch_size=20)
    
    # Save results
    if results:
        save_week1_results(results)
        print(f"✅ Week 1 Complete: {len(results)} images processed successfully")
    else:
        print("❌ Week 1 Failed: No results obtained")

def save_week1_results(results):
    """Save Week 1 results."""
    data = []
    for result in results:
        for ocr_result in result['results']:
            for text_item in ocr_result['texts']:
                data.append({
                    'image': result['image'],
                    'text': text_item['text'],
                    'confidence': text_item['confidence'],
                    'engine': text_item['engine'],
                    'technique': ocr_result['technique']
                })
    
    df = pd.DataFrame(data)
    df.to_csv('results/week1_hybrid_results.csv', index=False)
    print(f"💾 Saved {len(data)} text entries")

if __name__ == "__main__":
    main_week1()