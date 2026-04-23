# =========================
# DATA PATH
# =========================

train_images_path = "./source/dataset/mnist/train-images.idx3-ubyte"
train_labels_path = "./source/dataset/mnist/train-labels.idx1-ubyte"

test_images_path  = "./source/dataset/mnist/t10k-images.idx3-ubyte"
test_labels_path  = "./source/dataset/mnist/t10k-labels.idx1-ubyte"


# =========================
# MODEL
# =========================

input_size = 784
hidden_sizes = [128, 64]
output_size = 10

sizes = [input_size] + hidden_sizes + [output_size]

loss_type = "cross_entropy"   # "mse" or "cross_entropy"


# =========================
# TRAINING
# =========================

epochs = 30
batch_size = 32
learning_rate = 0.5
save_every_epochs = 10
shuffle = True


# =========================
# REGULARIZATION
# =========================

use_l2 = True
lmbda = 5.0    # L2 regularization strength


# =========================
# SAVE MODEL
# =========================

save_model_path = "./source/save/mnist_model.npz"
check_point_dir = "./source/save/checkpoints"