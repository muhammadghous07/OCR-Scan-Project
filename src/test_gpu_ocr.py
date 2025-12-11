import os
import cv2
from paddleocr import PaddleOCR

# Force GPU usage
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

def test_gpu_ocr():
    """Test GPU OCR with simple image."""
    print("🧪 TESTING GPU OCR COMPATIBILITY")
    print("=" * 40)
    
    # Test with different GPU configurations
    configs = [
        {
            'name': 'Default GPU',
            'use_gpu': True,
            'gpu_mem': 500,
            'use_tensorrt': False,
            'precision': 'fp32'
        },
        {
            'name': 'GPU Low Memory', 
            'use_gpu': True,
            'gpu_mem': 200,
            'use_tensorrt': False,
            'precision': 'fp32'
        }
    ]
    
    test_image = "data/bajaj_reports/100.jpg"
    
    if not os.path.exists(test_image):
        print("❌ Test image not found")
        return
    
    for config in configs:
        print(f"\n🔧 Testing: {config['name']}")
        print("-" * 30)
        
        try:
            ocr = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=config['use_gpu'],
                gpu_mem=config['gpu_mem'],
                use_tensorrt=config['use_tensorrt'],
                precision=config['precision'],
                show_log=False,
                drop_score=0.5
            )
            
            img = cv2.imread(test_image)
            if img is None:
                print("   ❌ Cannot read test image")
                continue
            
            # Simple preprocessing
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            rgb_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            
            result = ocr.ocr(rgb_img, cls=True)
            
            if result and result[0]:
                print(f"   ✅ Text detected: {len(result[0])} boxes")
                
                # Show first few results with confidence
                for i, line in enumerate(result[0][:3]):
                    text = line[1][0]
                    confidence = line[1][1]
                    print(f"      {i+1}. '{text}' (conf: {confidence})")
            else:
                print("   ❌ No text detected")
                
        except Exception as e:
            print(f"   💥 Error: {e}")

if __name__ == "__main__":
    test_gpu_ocr()