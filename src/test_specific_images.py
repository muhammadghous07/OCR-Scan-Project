import os
import cv2
from paddleocr import PaddleOCR

# Force GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

def test_specific_images():
    """Test specific images that should have text."""
    print("🧪 TESTING SPECIFIC IMAGES WITH GPU")
    print("=" * 45)
    
    ocr = PaddleOCR(
        use_angle_cls=True,
        lang='en',
        use_gpu=True,
        drop_score=0.3,
        show_log=False
    )
    
    # Test images that showed text in debug
    test_images = ['100.jpg', '101.jpg', '102.jpg', '105.jpg']
    
    for img_name in test_images:
        img_path = f"data/bajaj_reports/{img_name}"
        
        print(f"\n📷 TESTING: {img_name}")
        print("-" * 30)
        
        img = cv2.imread(img_path)
        if img is None:
            print("❌ Cannot read image")
            continue
        
        # Apply resizing (which worked in debug)
        h, w = img.shape[:2]
        print(f"   Original: {w}x{h}")
        
        # Resize to 600x800 (which worked)
        if w > 600:
            new_w = 600
            new_h = int(h * 600 / w)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            print(f"   Resized: {new_w}x{new_h}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rgb_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        
        result = ocr.ocr(rgb_img, cls=True)
        
        if result and result[0]:
            print(f"   ✅ SUCCESS: Detected {len(result[0])} text boxes")
            
            for i, line in enumerate(result[0][:5]):  # Show first 5
                text = line[1][0].strip()
                confidence = float(line[1][1])
                print(f"      {i+1}. '{text}' (conf: {confidence:.3f})")
        else:
            print("   ❌ FAILED: No text detected")

if __name__ == "__main__":
    test_specific_images()