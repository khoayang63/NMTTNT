#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
HƯỚNG DẪN NHANH - CHẠY DỰ ĐOÁN CHỮSỐ
=====================================

Chạy file này: python quick_start.py
"""

import os
import sys
import numpy as np

def print_menu():
    """In menu hướng dẫn"""
    # os.system('cls' if os.name == 'nt' else 'clear')  # Clear screen
    
    print("\n" + "="*70)
    print("  🎯 CHƯƠNG TRÌNH DỰ ĐOÁN CHỮSỐ MNIST - HƯỚNG DẪN NHANH")
    print("="*70)
    
    print("\n📋 LỰA CHỌN:")
    print("  1. Train model (nếu chưa train) - mất ~1-2 phút")
    print("  2. Dự đoán chữ số - chế độ interactive")
    print("  3. Test dự đoán một ảnh (demo)")
    print("  4. Test dự đoán batch (demo)")
    print("  5. Xem hướng dẫn chi tiết")
    print("  6. Thoát")
    
    print("\n" + "-"*70)
    choice = input("Nhập lựa chọn (1/2/3/4/5/6): ").strip()
    print("-"*70)
    
    return choice


def option_train():
    """Tùy chọn 1: Train model"""
    print("\n⏳ Đang train model...")
    print("📌 Lưu ý: Quá trình này sẽ mất ~1-2 phút")
    print("         Model sẽ được lưu tại: source/save/mnist_model.npz")
    print()
    
    os.chdir('source')
    os.system('python train.py')
    os.chdir('..')
    
    input("\nNhấn Enter để tiếp tục...")


def option_predict():
    """Tùy chọn 2: Dự đoán interactive"""
    print("\n🎯 Vào chế độ DỰ ĐOÁN INTERACTIVE")
    print("   Bạn có thể:")
    print("   - Chọn ảnh từ test set")
    print("   - Tải ảnh từ file")
    print("   - Xem những ảnh bị đoán sai")
    print()
    
    os.system('python predict.py')


def option_test_single():
    """Tùy chọn 3: Test dự đoán một ảnh"""
    print("\n🔬 TEST - DỰ ĐOÁN MỘT ẢNH (DEMO)")
    print()
    
    try:
        import sys
        sys.path.insert(0, 'source')
        from source.model import load_model
        from source.predict import predict_single_image
        from source.utils import load_data
        import source.config
        import numpy as np
        
        # Kiểm tra model
        if not os.path.exists(source.config.save_model_path):
            print("⚠️  Model chưa được train!")
            print("    Vui lòng chọn tùy chọn 1 để train model trước")
            input("\nNhấn Enter để quay lại menu...")
            return
        
        # Tải model
        print("  [1/3] Tải model...")
        model = load_model(source.config.save_model_path)
        print("  ✓ Model tải thành công")
        
        # Tải dữ liệu test
        print("  [2/3] Tải dữ liệu test...")
        X_test, y_test, _, _ = load_data(one_hot_encode=False)
        print(f"  ✓ Tải {len(X_test)} ảnh test")
        
        # Lấy 5 ảnh random
        print("  [3/3] Dự đoán 5 ảnh random từ test set...")
        indices = np.random.choice(len(X_test), 5, replace=False)
        
        print("\n  " + "-"*50)
        for i, idx in enumerate(indices, 1):
            img = X_test[idx]
            true_label = y_test[idx]
            
            pred, conf = predict_single_image(model, img)
            
            status = "✓ ĐÚNG" if pred == true_label else "✗ SAI"
            
            print(f"  Ảnh {i}:")
            print(f"    Chỉ số: {idx}")
            print(f"    Dự đoán: {pred} (tin cậy: {conf*100:.2f}%)")
            print(f"    Thật: {true_label}")
            print(f"    {status}")
            print()
        
        print("  " + "-"*50)
        
    except Exception as e:
        print(f"\n❌ LỖI: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nNhấn Enter để quay lại menu...")


def option_test_batch():
    """Tùy chọn 4: Test dự đoán batch"""
    print("\n🔬 TEST - DỰ ĐOÁN BATCH (DEMO)")
    print()
    
    try:
        import sys
        sys.path.insert(0, 'source')
        from source.model import load_model
        from source.predict import predict_batch, visualize_predictions
        from source.utils import load_data
        from source import config
        
        # Kiểm tra model
        if not os.path.exists(config.save_model_path):
            print("⚠️  Model chưa được train!")
            print("    Vui lòng chọn tùy chọn 1 để train model trước")
            input("\nNhấn Enter để quay lại menu...")
            return
        
        # Tải model
        print("  [1/3] Tải model...")
        model = load_model(config.save_model_path)
        print("  ✓ Model tải thành công")
        
        # Tải dữ liệu test
        print("  [2/3] Tải dữ liệu test...")
        X_test, y_test, _, _ = load_data(one_hot_encode=False)
        print(f"  ✓ Tải {len(X_test)} ảnh test")
        
        # Dự đoán batch 100 ảnh
        print("  [3/3] Dự đoán 100 ảnh test...")
        test_imgs = X_test[:100]
        test_labels = y_test[:100]
        
        preds, probs = predict_batch(model, test_imgs)
        
        accuracy = (preds == test_labels).sum() / len(test_labels)
        
        print("\n  " + "-"*50)
        print(f"  Độ chính xác trên 100 ảnh: {accuracy*100:.2f}%")
        print(f"  Ảnh đúng: {(preds == test_labels).sum()}/100")
        print(f"  Ảnh sai: {(preds != test_labels).sum()}/100")
        print("  " + "-"*50)
        
        # Vẽ kết quả
        print("\n  📊 Hiển thị 20 ảnh đầu tiên (hình sẽ bật lên)...")
        visualize_predictions(test_imgs, preds, test_labels, num_display=20)
        
    except Exception as e:
        print(f"\n❌ LỖI: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nNhấn Enter để quay lại menu...")


def option_help():
    """Tùy chọn 5: Hướng dẫn chi tiết"""
    print("""
╔════════════════════════════════════════════════════════════════════╗
║               HƯỚNG DẪN CHI TIẾT CHỨC NĂNG PREDICT.PY              ║
╚════════════════════════════════════════════════════════════════════╝

📁 CẤU TRÚC FILE:
  source/
    ├── config.py       - Cấu hình (đường dẫn, kích thước model, etc)
    ├── model.py        - Neural network + Loss + DataLoader
    ├── utils.py        - Load MNIST + vẽ ảnh
    ├── train.py        - Train model
    └── predict.py      - DỰ ĐOÁN (MỚI!)

📖 5 CHỨC NĂNG PREDICT.PY:

1️⃣  predict_single_image(model, image)
    └─ Dự đoán một ảnh
    ├─ Input: ảnh shape (784,) hoặc (28, 28)
    └─ Output: số (0-9) + độ tin cậy (0-1)

2️⃣  predict_batch(model, images)
    └─ Dự đoán nhiều ảnh
    ├─ Input: ảnh shape (N, 784) hoặc (N, 28, 28)
    └─ Output: predictions (N,) + probabilities (N, 10)

3️⃣  visualize_predictions(images, predictions, true_labels)
    └─ Vẽ ảnh + kết quả
    ├─ Tiêu đề xanh: ✓ ĐÚNG
    └─ Tiêu đề đỏ: ✗ SAI

4️⃣  find_misclassified(model, test_images, test_labels)
    └─ Tìm ảnh bị đoán sai
    ├─ Trả về: ảnh sai + dự đoán + nhãn thật
    └─ Hữu ích để debug model

5️⃣  interactive_mode(model, test_images, test_labels)
    └─ Chế độ nhập interactive (CHÍNH THỨC!)
    ├─ Tùy chọn 1: Chọn ảnh từ test set (0-9999)
    ├─ Tùy chọn 2: Tải ảnh từ file (.png/.jpg/.bmp)
    ├─ Tùy chọn 3: Xem những ảnh bị đoán sai
    └─ Tùy chọn 4: Thoát

🚀 CÁCH CHẠY:

   $ cd source
   $ python train.py     # Train model (nếu chưa có)
   $ python predict.py   # Chế độ interactive

💻 VÍ DỤ CODE:

   from model import load_model
   from predict import predict_single_image
   import config
   import numpy as np

   # Tải model
   model = load_model(config.save_model_path)

   # Dự đoán một ảnh random
   image = np.random.rand(28, 28)  # Ảnh 28x28
   digit, confidence = predict_single_image(model, image)
   print(f"Dự đoán: {digit}, Tin cậy: {confidence*100:.2f}%")

📌 LƯU Ý QUAN TRỌNG:

   ✓ Ảnh đầu vào có thể ở BẤT KỲ kích thước nào
   ✓ Tự động resize về 28x28
   ✓ Hỗ trợ .png, .jpg, .bmp
   ✓ Tự động chuẩn hóa [0, 1]

""")
    
    input("Nhấn Enter để quay lại menu...")


def main():
    """Main loop"""
    while True:
        choice = print_menu()
        
        if choice == '1':
            option_train()
        elif choice == '2':
            option_predict()
        elif choice == '3':
            option_test_single()
        elif choice == '4':
            option_test_batch()
        elif choice == '5':
            option_help()
        elif choice == '6':
            print("\n👋 Tạm biệt!\n")
            break
        else:
            print("\n⚠️  Lựa chọn không hợp lệ!")
            input("Nhấn Enter để tiếp tục...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⛔ Chương trình bị dừng")
        sys.exit(0)
