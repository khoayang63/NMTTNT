# Test script - Kiểm tra import và các hàm cơ bản
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'source'))

print("=" * 60)
print("TEST IMPORT predict.py")
print("=" * 60)

try:
    print("\n[1/5] Import config...")
    import config
    print("✓ Import config thành công")
    
    print("\n[2/5] Import model...")
    from model import load_model
    print("✓ Import model thành công")
    
    print("\n[3/5] Import utils...")
    from utils import load_data
    print("✓ Import utils thành công")
    
    print("\n[4/5] Import predict...")
    from source.predict import (
        predict_single_image, 
        predict_batch, 
        visualize_predictions,
        find_misclassified
    )
    print("✓ Import predict thành công")
    
    print("\n[5/5] Kiểm tra model file...")
    if os.path.exists(config.save_model_path):
        print(f"✓ Model file tồn tại: {config.save_model_path}")
        
        # Tải model
        print("\n[BONUS] Tải model...")
        model = load_model(config.save_model_path)
        print(f"✓ Model tải thành công")
        print(f"  - Sizes: {model.sizes}")
        print(f"  - Cost: {model.cost.loss_type}")
    else:
        print(f"⚠️  Model file không tồn tại: {config.save_model_path}")
        print("(Điều này bình thường nếu chưa train)")
    
    print("\n" + "=" * 60)
    print("✓ TẤT CẢ TEST PASSED!")
    print("=" * 60)
    
except Exception as e:
    print(f"\n❌ LỖI: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
