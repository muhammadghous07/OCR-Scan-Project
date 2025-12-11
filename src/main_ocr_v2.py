# main_ocr_v2.py
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from paddleocr import PaddleOCR
import matplotlib.pyplot as plt
import time
import logging

# GPU Configuration
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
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

class Week2OCRAdvanced:
    def __init__(self):
        print("🚀 WEEK 2: ADVANCED HYBRID OCR PROCESSING")
        print("=" * 60)
        self.ocr_engine = HybridOCREngine()
        os.makedirs('results', exist_ok=True)
        os.makedirs('comparison', exist_ok=True)
    
    def comprehensive_preprocessing(self, img):
        """Advanced preprocessing techniques comparison."""
        if img is None:
            return []
        
        h, w = img.shape[:2]
        print(f"   📐 Image Size: {w}x{h}")
        
        # Resize if needed
        if max(w, h) > 1600:
            scale = 1600 / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), cv2.INTER_CUBIC)
            print(f"   🔄 Resized to: {new_w}x{new_h}")
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        techniques = []
        
        # Multiple preprocessing techniques
        techniques.append(('original', gray))
        
        # CLAHE variations
        clahe1 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        techniques.append(('clahe_2.0', clahe1.apply(gray)))
        
        clahe2 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        techniques.append(('clahe_3.0', clahe2.apply(gray)))
        
        # Denoising
        denoised = cv2.fastNlMeansDenoising(gray, h=15)
        techniques.append(('denoised', denoised))
        
        # Thresholding
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        techniques.append(('otsu', otsu))
        
        adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 11, 2)
        techniques.append(('adaptive', adaptive))
        
        return techniques
    
    def process_week2(self, max_images=None):
        """Week 2 comprehensive processing."""
        dataset_path = "data/bajaj_reports"
        
        if not os.path.exists(dataset_path):
            print(f"❌ Dataset path not found: {dataset_path}")
            return
        
        all_images = list(Path(dataset_path).rglob('*.jpg')) + list(Path(dataset_path).rglob('*.png'))
        
        if not all_images:
            print("❌ No images found in dataset")
            return
        
        if max_images:
            all_images = all_images[:max_images]
        
        print(f"🎯 Week 2: Processing {len(all_images)} images with advanced techniques")
        
        comparison_results = []
        engine_stats = {'GPU': 0, 'CPU': 0}
        
        for i, img_path in enumerate(all_images):
            print(f"\n{'='*50}")
            print(f"📊 Image {i+1}/{len(all_images)}: {os.path.basename(img_path)}")
            
            img = cv2.imread(str(img_path))
            if img is None:
                print("   ❌ Could not read image")
                continue
            
            techniques = self.comprehensive_preprocessing(img)
            image_results = []
            
            for tech_name, processed_img in techniques:
                print(f"   🛠️  Testing: {tech_name}")
                
                if len(processed_img.shape) == 2:
                    rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2BGR)
                else:
                    rgb_img = processed_img
                
                result = self.ocr_engine.smart_ocr_detection(rgb_img, tech_name)
                engine_stats[result['engine']] += 1
                image_results.append(result)
                
                # Show quick results
                if result['texts']:
                    print(f"      ✅ {result['engine']}: {len(result['texts'])} texts, Time: {result['time']:.2f}s")
                    if result['texts']:
                        sample = result['texts'][0]['text']
                        if len(sample) > 30:
                            sample = sample[:27] + "..."
                        print(f"      Sample: '{sample}'")
                else:
                    print(f"      ❌ No texts detected")
            
            comparison_results.append({
                'image': os.path.basename(img_path),
                'results': image_results
            })
        
        print(f"\n🔧 Final Engine Usage: GPU={engine_stats['GPU']}, CPU={engine_stats['CPU']}")
        
        self.save_week2_results(comparison_results)
        self.generate_visualizations(comparison_results)
        
        return comparison_results
    
    def save_week2_results(self, results):
        """Save Week 2 comparison results."""
        # Technique comparison data
        comparison_data = []
        detailed_data = []
        
        for result in results:
            for ocr_result in result['results']:
                comparison_data.append({
                    'image': result['image'],
                    'technique': ocr_result['technique'],
                    'engine': ocr_result['engine'],
                    'text_count': len(ocr_result['texts']),
                    'processing_time': ocr_result['time'],
                    'avg_confidence': np.mean([t['confidence'] for t in ocr_result['texts']]) if ocr_result['texts'] else 0
                })
                
                # Detailed text data
                for text_item in ocr_result['texts']:
                    detailed_data.append({
                        'image': result['image'],
                        'technique': ocr_result['technique'],
                        'engine': ocr_result['engine'],
                        'text': text_item['text'],
                        'confidence': text_item['confidence']
                    })
        
        # Save to CSV
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison.to_csv('results/week2_technique_comparison.csv', index=False)
        
        df_detailed = pd.DataFrame(detailed_data)
        df_detailed.to_csv('results/week2_detailed_texts.csv', index=False)
        
        print(f"💾 Week 2 results saved:")
        print(f"   - results/week2_technique_comparison.csv ({len(comparison_data)} rows)")
        print(f"   - results/week2_detailed_texts.csv ({len(detailed_data)} rows)")

    def generate_visualizations(self, results):
        """Generate visualization plots for Week 2."""
        print("\n📊 Generating visualizations...")
        
        # Prepare data for visualization
        tech_data = {}
        engine_data = {'GPU': 0, 'CPU': 0}
        
        for result in results:
            for ocr_result in result['results']:
                tech = ocr_result['technique']
                engine = ocr_result['engine']
                
                if tech not in tech_data:
                    tech_data[tech] = {
                        'text_counts': [],
                        'times': [],
                        'success_count': 0
                    }
                
                tech_data[tech]['text_counts'].append(len(ocr_result['texts']))
                tech_data[tech]['times'].append(ocr_result['time'])
                
                if len(ocr_result['texts']) > 0:
                    tech_data[tech]['success_count'] += 1
                
                engine_data[engine] += 1
        
        # Create visualization plots
        plt.figure(figsize=(15, 12))
        
        # Plot 1: Text Count by Technique
        plt.subplot(2, 2, 1)
        tech_names = list(tech_data.keys())
        avg_texts = [np.mean(tech_data[tech]['text_counts']) for tech in tech_names]
        colors = plt.cm.Set3(np.linspace(0, 1, len(tech_names)))
        bars = plt.bar(tech_names, avg_texts, color=colors, edgecolor='black')
        plt.title('Average Text Count by Technique', fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Average Text Count')
        
        # Add value labels on bars
        for bar, value in zip(bars, avg_texts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Processing Time by Technique
        plt.subplot(2, 2, 2)
        avg_times = [np.mean(tech_data[tech]['times']) for tech in tech_names]
        bars = plt.bar(tech_names, avg_times, color='lightcoral', edgecolor='black')
        plt.title('Average Processing Time by Technique', fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Time (seconds)')
        
        # Add value labels
        for bar, value in zip(bars, avg_times):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.2f}s', ha='center', va='bottom', fontweight='bold')
        
        # Plot 3: Engine Usage Distribution
        plt.subplot(2, 2, 3)
        engine_names = list(engine_data.keys())
        engine_counts = list(engine_data.values())
        colors = ['#ff9999', '#66b3ff']
        plt.pie(engine_counts, labels=engine_names, autopct='%1.1f%%', 
                colors=colors, startangle=90)
        plt.title('Engine Usage Distribution', fontweight='bold')
        
        # Plot 4: Success Rate by Technique
        plt.subplot(2, 2, 4)
        success_rates = []
        for tech in tech_names:
            total_tests = len(results)  # Each technique tested on each image
            success_rate = (tech_data[tech]['success_count'] / total_tests) * 100
            success_rates.append(success_rate)
        
        bars = plt.bar(tech_names, success_rates, color='lightgreen', edgecolor='black')
        plt.title('Success Rate by Technique (%)', fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Success Rate (%)')
        plt.ylim(0, 100)
        
        # Add value labels
        for bar, value in zip(bars, success_rates):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('comparison/week2_performance_analysis.png', dpi=150, bbox_inches='tight')
        plt.savefig('results/week2_visualization.png', dpi=150, bbox_inches='tight')
        print("📊 Visualizations saved:")
        print("   - comparison/week2_performance_analysis.png")
        print("   - results/week2_visualization.png")
        
        # Generate performance report
        self.generate_performance_report(tech_data, engine_data)
    
    def generate_performance_report(self, tech_data, engine_data):
        """Generate text performance report."""
        print("\n📈 WEEK 2 PERFORMANCE REPORT:")
        print("=" * 50)
        
        total_technique_tests = sum(len(tech_data[tech]['text_counts']) for tech in tech_data)
        
        print(f"Total Technique Tests: {total_technique_tests}")
        print(f"Engine Usage - GPU: {engine_data['GPU']}, CPU: {engine_data['CPU']}")
        
        print("\nTechnique Performance Summary:")
        print("-" * 40)
        
        for tech in tech_data:
            avg_texts = np.mean(tech_data[tech]['text_counts'])
            avg_time = np.mean(tech_data[tech]['times'])
            success_rate = (tech_data[tech]['success_count'] / len(tech_data[tech]['text_counts'])) * 100
            
            print(f"{tech:15} | Texts: {avg_texts:5.1f} | Time: {avg_time:5.2f}s | Success: {success_rate:5.1f}%")

# Run Week 2
if __name__ == "__main__":
    print("Starting Week 2 Advanced OCR Processing...")
    week2 = Week2OCRAdvanced()
    results = week2.process_week2(max_images=10)  # Process first 10 for testing
    print("\n✅ Week 2 Processing Complete!")