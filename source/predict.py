# ============================================================================
# FILE: predict.py - CHỨC NĂNG DỰ ĐOÁN CHỮSỐ MNIST
# ============================================================================
# Các hàm dự đoán số từ ảnh bao gồm:
# 1. predict_single_image() - Dự đoán một ảnh
# 2. predict_batch() - Dự đoán nhiều ảnh
# 3. visualize_predictions() - Vẽ kết quả bằng matplotlib
# 4. find_misclassified() - Tìm những ảnh bị dự đoán sai
# 5. interactive_mode() - Chế độ nhập ảnh/chọn mẫu liên tục

import numpy as np
import os
import config
from model import load_model
from utils import load_data, load_mnist_images
import matplotlib.pyplot as plt
from PIL import Image


# ============================================================================
# 1. DỰ ĐOÁN MỘT ẢNH
# ============================================================================
def predict_single_image(model, image):
    """
    Dự đoán chữ số từ một ảnh đơn lẻ
    
    Args:
        model: Mô hình neural network đã train
        image: Array ảnh, có thể là:
               - Shape (784,): vector 1D
               - Shape (28, 28): ảnh 2D
               
    Returns:
        tuple: (predicted_digit, confidence)
               - predicted_digit: số được dự đoán (0-9)
               - confidence: độ tin cậy (0-1)
    """
    # Xử lý input: chuyển ảnh 2D về vector 1D nếu cần
    if image.ndim == 2:
        image = image.flatten()
    
    # Chuẩn hóa ảnh về [0, 1] nếu chưa chuẩn hóa
    if image.max() > 1:
        image = image / 255.0
    
    # Thêm batch dimension: (784,) → (1, 784)
    image = image.reshape(1, -1)
    
    # Dự đoán (forward pass)
    logits = model.feed_forward(image)  # Output chưa qua softmax
    
    # Tính softmax để lấy xác suất
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probabilities = exp / np.sum(exp, axis=1, keepdims=True)
    
    # Lấy kết quả
    predicted_digit = np.argmax(probabilities[0])
    confidence = probabilities[0, predicted_digit]
    
    return predicted_digit, confidence


# ============================================================================
# 2. DỰ ĐOÁN NHIỀU ẢNH
# ============================================================================
def predict_batch(model, images):
    """
    Dự đoán chữ số từ nhiều ảnh cùng lúc
    
    Args:
        model: Mô hình neural network đã train
        images: Array ảnh, shape (N, 784) hoặc (N, 28, 28)
                N = số lượng ảnh
                
    Returns:
        tuple: (predictions, probabilities)
               - predictions: Array (N,) - số dự đoán cho mỗi ảnh
               - probabilities: Array (N, 10) - xác suất cho 10 class
    """
    # Xử lý input: nếu ảnh 3D chuyển về 2D
    if images.ndim == 3:
        images = images.reshape(images.shape[0], -1)
    
    # Chuẩn hóa ảnh
    if images.max() > 1:
        images = images / 255.0
    
    # Dự đoán batch
    logits = model.feed_forward(images)  # Shape: (N, 10)
    
    # Tính softmax
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probabilities = exp / np.sum(exp, axis=1, keepdims=True)
    
    # Lấy kết quả
    predictions = np.argmax(probabilities, axis=1)
    
    return predictions, probabilities


# ============================================================================
# 3. VẼ KẾT QUẢ BẰNG MATPLOTLIB
# ============================================================================
def visualize_predictions(images, predictions, true_labels=None, num_display=20):
    """
    Vẽ ảnh cùng kết quả dự đoán (và nhãn thật nếu có)
    
    Args:
        images: Array ảnh, shape (N, 784) hoặc (N, 28, 28)
        predictions: Array dự đoán, shape (N,)
        true_labels: Array nhãn thật (optional), shape (N,)
        num_display: Số ảnh hiển thị (mặc định 20)
    """
    # Xử lý input ảnh
    if images.ndim == 2 and images.shape[1] == 784:
        display_images = images[:num_display].reshape(-1, 28, 28)
    else:
        display_images = images[:num_display]
    
    # Chuẩn hóa ảnh để hiển thị
    if display_images.max() > 1:
        display_images = display_images / 255.0
    
    num_display = min(num_display, len(display_images))
    
    # Cấu hình layout
    cols = 5  # 5 ảnh mỗi dòng
    rows = int(np.ceil(num_display / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_display):
        ax = axes[i // cols, i % cols]
        
        # Vẽ ảnh
        ax.imshow(display_images[i], cmap='gray')
        
        # Tạo title
        pred = predictions[i]
        if true_labels is not None:
            true_label = true_labels[i]
            # Nếu dự đoán sai, hiển thị màu đỏ
            color = 'red' if pred != true_label else 'green'
            title = f"Dự đoán: {pred}\nThật: {true_label}"
            ax.set_title(title, color=color, fontsize=10)
        else:
            title = f"Dự đoán: {pred}"
            ax.set_title(title, fontsize=10)
        
        ax.axis('off')
    
    # Ẩn các subplot trống
    for i in range(num_display, rows * cols):
        axes[i // cols, i % cols].axis('off')
    
    plt.tight_layout()
    plt.show()


# ============================================================================
# 4. TÌM NHỮNG ẢNH BỊ ĐỘN SAI
# ============================================================================
def find_misclassified(model, test_images, test_labels, max_results=100):
    """
    Tìm những ảnh mà model dự đoán sai
    
    Args:
        model: Mô hình neural network đã train
        test_images: Array ảnh test, shape (N, 784) hoặc (N, 28, 28)
        test_labels: Array nhãn thật, shape (N,)
        max_results: Số lượng kết quả tối đa trả về
        
    Returns:
        tuple: (misclassified_images, predictions, true_labels, indices)
               - misclassified_images: Ảnh bị dự đoán sai
               - predictions: Dự đoán của model
               - true_labels: Nhãn thật
               - indices: Vị trí trong test set
    """
    # Dự đoán toàn bộ
    predictions, _ = predict_batch(model, test_images)
    
    # Tìm vị trí đoán sai
    misclassified_mask = predictions != test_labels
    misclassified_indices = np.where(misclassified_mask)[0]
    
    # Giới hạn số lượng
    misclassified_indices = misclassified_indices[:max_results]
    
    # Lấy dữ liệu
    if test_images.ndim == 2 and test_images.shape[1] == 784:
        misclassified_images = test_images[misclassified_indices]
    else:
        misclassified_images = test_images[misclassified_indices]
    
    misclassified_preds = predictions[misclassified_indices]
    misclassified_true = test_labels[misclassified_indices]
    
    print(f"\nTìm thấy {len(misclassified_indices)} ảnh bị dự đoán sai (hiển thị tối đa {max_results})")
    print(f"Tỷ lệ dự đoán sai: {len(misclassified_indices) / len(test_labels) * 100:.2f}%")
    
    return misclassified_images, misclassified_preds, misclassified_true, misclassified_indices


# ============================================================================
# 5. CHẾ ĐỘ NHẬP INTERACTIVE
# ============================================================================
def interactive_mode(model, test_images, test_labels):
    """
    Chế độ nhập liên tục - cho phép người dùng:
    - Chọn mẫu từ test set
    - Nhập đường dẫn ảnh
    - Xem ảnh được dự đoán sai
    
    Args:
        model: Mô hình neural network đã train
        test_images: Array ảnh test
        test_labels: Array nhãn test
    """
    print("\n" + "="*60)
    print("CHẾ ĐỘ NHẬP INTERACTIVE - DỰ ĐOÁN CHỮSỐ")
    print("="*60)
    
    while True:
        print("\nChọn một trong các tùy chọn:")
        print("1. Dự đoán từ một chỉ số trong test set")
        print("2. Dự đoán từ đường dẫn file ảnh")
        print("3. Xem những ảnh bị đoán sai")
        print("4. Thoát")
        
        choice = input("\nNhập lựa chọn (1/2/3/4): ").strip()
        
        if choice == '1':
            # ===== TÙY CHỌN 1: Chỉ số test set =====
            try:
                idx = int(input(f"Nhập chỉ số (0-{len(test_images)-1}): "))
                if not (0 <= idx < len(test_images)):
                    print(f"⚠️  Chỉ số không hợp lệ!")
                    continue
                
                img = test_images[idx]
                true_label = test_labels[idx]
                
                pred, conf = predict_single_image(model, img)
                
                print(f"\n{'='*40}")
                print(f"Chỉ số: {idx}")
                print(f"Dự đoán: {pred} (độ tin cậy: {conf*100:.2f}%)")
                print(f"Nhãn thật: {true_label}")
                
                if pred == true_label:
                    print("✓ Dự đoán ĐÚNG!")
                else:
                    print("✗ Dự đoán SAI!")
                print(f"{'='*40}")
                
                # Vẽ ảnh
                plt.figure(figsize=(3, 3))
                if img.ndim == 1:
                    img_display = img.reshape(28, 28)
                else:
                    img_display = img
                
                if img_display.max() > 1:
                    img_display = img_display / 255.0
                
                plt.imshow(img_display, cmap='gray')
                title = f"Dự đoán: {pred} | Thật: {true_label}"
                color = 'green' if pred == true_label else 'red'
                plt.title(title, color=color, fontsize=12)
                plt.axis('off')
                plt.tight_layout()
                plt.show()
                
            except ValueError:
                print("⚠️  Vui lòng nhập số nguyên!")
                continue
        
        elif choice == '2':
            # ===== TÙY CHỌN 2: Đường dẫn file ảnh =====
            img_path = input("Nhập đường dẫn file ảnh (.png, .jpg, .bmp): ").strip()
            
            try:
                # Đọc ảnh
                pil_img = Image.open(img_path).convert('L')  # Chuyển thành grayscale
                
                # Resize về 28x28
                pil_img = pil_img.resize((28, 28))
                
                # Chuyển thành numpy array
                img_array = np.array(pil_img, dtype=np.float32)
                
                # Chuẩn hóa
                img_array = img_array / 255.0
                
                # Dự đoán
                pred, conf = predict_single_image(model, img_array)
                
                print(f"\n{'='*40}")
                print(f"File: {os.path.basename(img_path)}")
                print(f"Dự đoán: {pred} (độ tin cậy: {conf*100:.2f}%)")
                print(f"{'='*40}")
                
                # Vẽ ảnh
                plt.figure(figsize=(3, 3))
                plt.imshow(img_array, cmap='gray')
                plt.title(f"Dự đoán: {pred}", fontsize=12)
                plt.axis('off')
                plt.tight_layout()
                plt.show()
                
            except FileNotFoundError:
                print(f"⚠️  Không tìm thấy file: {img_path}")
                continue
            except Exception as e:
                print(f"⚠️  Lỗi khi đọc ảnh: {e}")
                continue
        
        elif choice == '3':
            # ===== TÙY CHỌN 3: Xem ảnh đoán sai =====
            print("\nĐang tìm ảnh bị dự đoán sai...")
            misclass_imgs, misclass_preds, misclass_true, misclass_idx = find_misclassified(
                model, test_images, test_labels, max_results=100
            )
            
            if len(misclass_imgs) > 0:
                visualize_predictions(misclass_imgs, misclass_preds, misclass_true, num_display=20)
            else:
                print("✓ Không tìm thấy ảnh bị dự đoán sai!")
        
        elif choice == '4':
            # ===== TÙY CHỌN 4: Thoát =====
            print("\nTạm biệt!")
            break
        
        else:
            print("⚠️  Lựa chọn không hợp lệ!")


# ============================================================================
# MAIN - HƯỚNG DẪN CHẠY
# ============================================================================
if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    print("\n" + "="*60)
    print("CHƯƠNG TRÌNH DỰ ĐOÁN CHỮSỐ MNIST")
    print("="*60)
    
    # ===== Bước 1: Tải model =====
    print("\n[1/4] Tải mô hình...")
    if not os.path.exists(config.save_model_path):
        print(f"⚠️  Không tìm thấy model tại: {config.save_model_path}")
        print("Vui lòng train model trước (chạy train.py)")
        exit(1)
    
    model = load_model(config.save_model_path)
    print("✓ Model tải thành công!")
    
    # ===== Bước 2: Tải dữ liệu test =====
    print("\n[2/4] Tải dữ liệu test...")
    X_test, y_test, _, _ = load_data(one_hot_encode=False)
    print(f"✓ Tải {len(X_test)} ảnh test")
    
    # ===== Bước 3: Đánh giá trên test set =====
    print("\n[3/4] Đánh giá model trên test set...")
    test_predictions, test_probabilities = predict_batch(model, X_test)
    test_accuracy = np.sum(test_predictions == y_test) / len(y_test)
    print(f"✓ Độ chính xác: {test_accuracy*100:.2f}%")
    
    # ===== Bước 4: Chế độ interactive =====
    print("\n[4/4] Vào chế độ interactive...\n")
    interactive_mode(model, X_test, y_test)
