import numpy as np
import config
import os
import math
import matplotlib.pyplot as plt

def load_mnist_images(path):
    with open(path, 'rb') as f:
        data = np.fromfile(f, dtype=np.uint8)

    magic = int.from_bytes(data[0:4], 'big')
    num_images = int.from_bytes(data[4:8], 'big')
    rows = int.from_bytes(data[8:12], 'big')
    cols = int.from_bytes(data[12:16], 'big')

    images = data[16:].reshape(num_images, rows * cols)

    # chuẩn hóa về [0,1]
    return images.astype(np.float32) / 255.0


def load_mnist_labels(path):
    with open(path, 'rb') as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)

    magic = int.from_bytes(data[0:4], 'big')
    num_labels = int.from_bytes(data[4:8], 'big')

    labels = data[8:]
    return labels

def one_hot(y, num_classes=10):
    return np.eye(num_classes)[y]

def plot_samples(X, y, num_samples=20):
    num_samples = min(num_samples, len(X))
    
    cols = 10                      # tối đa 10 ảnh mỗi dòng
    rows = math.ceil(num_samples / cols)

    plt.figure(figsize=(cols * 1.5, rows * 1.5))

    for i in range(num_samples):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(X[i].reshape(28, 28), cmap='gray')

        # xử lý one-hot hoặc label thường
        if y.ndim == 2:
            label = np.argmax(y[i])
        else:
            label = y[i]

        plt.title(str(label))
        plt.axis('off')

    plt.tight_layout()
    plt.show()


def load_data(one_hot_encode=True):
    X_train = load_mnist_images(config.train_images_path)
    y_train = load_mnist_labels(config.train_labels_path)

    X_test = load_mnist_images(config.test_images_path)
    y_test = load_mnist_labels(config.test_labels_path)

    if one_hot_encode:
        y_train = one_hot(y_train)
        y_test = one_hot(y_test)

    return X_train, y_train, X_test, y_test

def main():
    X_train, y_train, X_test, y_test = load_data()

    print("Train:", X_train.shape, y_train.shape)
    print("Test:", X_test.shape, y_test.shape)
    plot_samples(X_train, y_train, num_samples=20)
if __name__ == "__main__":
    main()