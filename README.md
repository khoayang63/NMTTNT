# Nhập Môn Thị Giác Máy Tính - Dự Đoán Chữ Số MNIST

## 📋 Mô Tả Dự Án

Dự án này xây dựng một mạng neural network để dự đoán chữ số viết tay từ dataset MNIST. Bao gồm:
- **Training**: Huấn luyện mô hình neural network multi-layer
- **Prediction**: Dự đoán chữ số từ ảnh đầu vào
- **Visualization**: Hiển thị kết quả bằng matplotlib

## 🗂️ Cấu Trúc Thư Mục

```
NMTTNT/
├── source/
│   ├── config.py          # Cấu hình: đường dẫn, kích thước model, hyperparameter
│   ├── model.py           # Mô hình neural network + DataLoader + Loss function
│   ├── utils.py           # Hàm load dữ liệu MNIST + vẽ ảnh
│   ├── train.py           # Script huấn luyện model
│   └── predict.py         # Script dự đoán chữ số từ ảnh (MỚI!)
├── dataset/
│   └── mnist/             # Dữ liệu MNIST (train + test)
├── save/
│   ├── mnist_model.npz    # Model đã huấn luyện
│   └── checkpoints/       # Checkpoint sau mỗi 10 epoch
└── README.md              # File này
```

## 🚀 Cách Chạy

### 1️⃣ Cài Đặt Môi Trường

```bash
# Tạo virtual environment (nếu chưa có)
python -m venv .venv

# Kích hoạt virtual environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Cài đặt dependencies
pip install -r requirements.txt
```

### 2️⃣ Huấn Luyện Model (nếu chưa train)

```bash
cd source
python train.py
```

**Kết quả**: Model được lưu tại `save/mnist_model.npz`

### 3️⃣ Dự Đoán Chữ Số - CHÍNH THỨC! 🎯

```bash
cd source
python predict.py
```

## 📖 Hướng Dẫn Chi Tiết Chức Năng predict.py

File `predict.py` cung cấp **5 chức năng chính**:

### **1. Dự Đoán Một Ảnh**

```python
from model import load_model
from predict import predict_single_image
import config

# Tải model
model = load_model(config.save_model_path)

# Dự đoán từ ảnh
# Ảnh có thể là shape (784,) hoặc (28, 28)
predicted_digit, confidence = predict_single_image(model, image)

print(f"Dự đoán: {predicted_digit}, Độ tin cậy: {confidence*100:.2f}%")
```

**Đầu vào**: 
- `image`: Array numpy shape (784,) hoặc (28, 28)

**Đầu ra**:
- `predicted_digit`: Số dự đoán (0-9)
- `confidence`: Độ tin cậy (0-1)

---

### **2. Dự Đoán Nhiều Ảnh Cùng Lúc**

```python
from predict import predict_batch

# Dự đoán batch
# images shape: (N, 784) hoặc (N, 28, 28)
predictions, probabilities = predict_batch(model, images)

print(f"Dự đoán: {predictions}")  # Array [0, 1, 2, ...]
print(f"Xác suất: {probabilities[0]}  # Array (N, 10)
```

**Đầu vào**:
- `images`: Array numpy shape (N, 784) hoặc (N, 28, 28)

**Đầu ra**:
- `predictions`: Array (N,) - số dự đoán cho mỗi ảnh
- `probabilities`: Array (N, 10) - xác suất cho 10 class

---

### **3. Vẽ Kết Quả Bằng Matplotlib**

```python
from predict import visualize_predictions
import matplotlib.pyplot as plt

# Vẽ ảnh + kết quả dự đoán
visualize_predictions(
    images=test_images[:20],
    predictions=test_predictions[:20],
    true_labels=test_labels[:20],    # Optional
    num_display=20
)
plt.show()
```

**Đầu vào**:
- `images`: Array ảnh
- `predictions`: Array dự đoán
- `true_labels`: Array nhãn thật (optional, để so sánh)
- `num_display`: Số ảnh hiển thị (mặc định 20)

**Kết quả**: Hiển thị ảnh trong lưới 5 cột
- Tiêu đề xanh ✓: Dự đoán ĐÚNG
- Tiêu đề đỏ ✗: Dự đoán SAI

---

### **4. Tìm Ảnh Bị Dự Đoán Sai**

```python
from predict import find_misclassified

# Tìm những ảnh model dự đoán sai
misclass_imgs, misclass_preds, misclass_true, indices = find_misclassified(
    model, 
    test_images, 
    test_labels,
    max_results=100
)

print(f"Tìm thấy {len(misclass_imgs)} ảnh sai")

# Vẽ những ảnh sai
visualize_predictions(misclass_imgs, misclass_preds, misclass_true)
```

**Đầu vào**:
- `model`: Mô hình đã train
- `test_images`: Ảnh test
- `test_labels`: Nhãn test
- `max_results`: Số lượng kết quả tối đa (mặc định 100)

**Đầu ra**:
- `misclass_imgs`: Ảnh bị sai
- `misclass_preds`: Dự đoán sai
- `misclass_true`: Nhãn thật
- `indices`: Vị trí trong test set

---

### **5. Chế Độ Interactive (Chính Thức!) 🎯**

```bash
python predict.py
```

Chương trình sẽ:
1. ✓ Tải model từ `save/mnist_model.npz`
2. ✓ Tải dữ liệu test
3. ✓ Đánh giá độ chính xác trên test set
4. 🎯 Vào chế độ interactive với **4 lựa chọn**:

#### **Tùy Chọn 1: Dự Đoán Từ Chỉ Số Test Set**
```
Nhập lựa chọn (1/2/3/4): 1
Nhập chỉ số (0-9999): 100

[Output]
Chỉ số: 100
Dự đoán: 7 (độ tin cậy: 98.45%)
Nhãn thật: 7
✓ Dự đoán ĐÚNG!
```

#### **Tùy Chọn 2: Dự Đoán Từ File Ảnh**
```
Nhập lựa chọn (1/2/3/4): 2
Nhập đường dẫn file ảnh (.png, .jpg, .bmp): path/to/my_digit.png

[Output]
File: my_digit.png
Dự đoán: 5 (độ tin cậy: 95.32%)
```

**Lưu ý**: Ảnh sẽ được:
- Chuyển thành grayscale
- Resize về 28x28
- Chuẩn hóa về [0, 1]

#### **Tùy Chọn 3: Xem Ảnh Bị Dự Đoán Sai**
```
Nhập lựa chọn (1/2/3/4): 3

[Program tự động]
Đang tìm ảnh bị dự đoán sai...
Tìm thấy 243 ảnh bị dự đoán sai (hiển thị tối đa 100)
Tỷ lệ dự đoán sai: 2.43%

[Hiển thị 20 ảnh sai đầu tiên - có nhãn thật so sánh]
```

#### **Tùy Chọn 4: Thoát**
```
Nhập lựa chọn (1/2/3/4): 4
Tạm biệt!
```

---

## 💡 Ví Dụ Sử Dụng Script

### Ví Dụ 1: Dự Đoán Một Ảnh Bất Kỳ

```python
# file: test_single.py
import numpy as np
from model import load_model
from predict import predict_single_image
import config

# Tải model
model = load_model(config.save_model_path)

# Tạo ảnh test (28x28)
test_image = np.random.rand(28, 28) * 255
test_image = test_image / 255.0

# Dự đoán
digit, conf = predict_single_image(model, test_image)
print(f"Dự đoán: {digit}, Tin cậy: {conf*100:.2f}%")
```

### Ví Dụ 2: Dự Đoán 100 Ảnh Test

```python
# file: test_batch.py
from model import load_model
from utils import load_data
from predict import predict_batch, visualize_predictions
import config

# Tải model và dữ liệu
model = load_model(config.save_model_path)
X_test, y_test, _, _ = load_data(one_hot_encode=False)

# Lấy 100 ảnh test
images = X_test[:100]
labels = y_test[:100]

# Dự đoán
predictions, probs = predict_batch(model, images)

# Tính độ chính xác
accuracy = (predictions == labels).sum() / len(labels)
print(f"Độ chính xác: {accuracy*100:.2f}%")

# Vẽ kết quả
visualize_predictions(images, predictions, labels, num_display=20)
```

### Ví Dụ 3: Tìm Và Vẽ Ảnh Bị Sai

```python
# file: test_misclassified.py
from model import load_model
from utils import load_data
from predict import find_misclassified, visualize_predictions
import config

model = load_model(config.save_model_path)
X_test, y_test, _, _ = load_data(one_hot_encode=False)

# Tìm ảnh sai
misclass_imgs, misclass_preds, misclass_true, idx = find_misclassified(
    model, X_test, y_test, max_results=100
)

# Vẽ những ảnh sai đầu tiên
if len(misclass_imgs) > 0:
    visualize_predictions(misclass_imgs[:20], misclass_preds[:20], misclass_true[:20])
```

---

## 📊 Cấu Hình Model

Trong `source/config.py`:

```python
# Kích thước model
input_size = 784      # 28 x 28
hidden_sizes = [128, 64]
output_size = 10

# Training
epochs = 30
batch_size = 32
learning_rate = 0.5
loss_type = "cross_entropy"

# Regularization
use_l2 = True
lmbda = 5.0
```

---

## 📈 Kết Quả Kỳ Vọng

Sau khi train **30 epoch**:
- **Độ chính xác**: ~97-98%
- **Tỷ lệ sai**: ~2-3%

---

## 🔧 Các Hàm Quan Trọng Trong predict.py

| Hàm | Công Dụng |
|-----|-----------|
| `predict_single_image()` | Dự đoán 1 ảnh |
| `predict_batch()` | Dự đoán nhiều ảnh |
| `visualize_predictions()` | Vẽ ảnh + kết quả |
| `find_misclassified()` | Tìm ảnh bị sai |
| `interactive_mode()` | Chế độ nhập interactiv |

---

## ⚠️ Các Lỗi Thường Gặp

### Lỗi: "Không tìm thấy model"
```
⚠️ Không tìm thấy model tại: ./save/mnist_model.npz
Vui lòng train model trước (chạy train.py)
```
**Giải pháp**: Chạy `python train.py` trước

### Lỗi: "Không tìm thấy file ảnh"
```
⚠️ Không tìm thấy file: path/to/image.png
```
**Giải pháp**: Kiểm tra đường dẫn ảnh, sử dụng đường dẫn tuyệt đối

### Lỗi: "Ảnh không hợp lệ"
```
⚠️ Lỗi khi đọc ảnh: ...
```
**Giải pháp**: Dùng ảnh .png/.jpg/.bmp, size không quan trọng (sẽ resize 28x28)

---

## 📝 Ghi Chú

- Ảnh đầu vào có thể ở bất kỳ kích thước nào, sẽ tự động resize về 28x28
- Model sử dụng **Cross Entropy Loss** + **Softmax** activation
- Hỗ trợ Python 3.6+

---

**Happy Predicting! 🎯**
