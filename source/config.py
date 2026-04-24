import os

# =========================
# DATA PATH
# =========================

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ROOT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "dataset", "mnist")

train_images_path = os.path.join(DATA_DIR, "train-images.idx3-ubyte")
train_labels_path = os.path.join(DATA_DIR, "train-labels.idx1-ubyte")

test_images_path = os.path.join(DATA_DIR, "t10k-images.idx3-ubyte")
test_labels_path = os.path.join(DATA_DIR, "t10k-labels.idx1-ubyte")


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

use_l1 = False
l1_lambda = 0.01  # L1 regularization strength

use_l2 = True
lmbda = 0.1    # L2 regularization strength

use_dropout = False
# One dropout rate per hidden layer in sizes. For config.sizes = [784, 128, 64, 10], there are 2 hidden layers.
dropout_rates = [0.2, 0.2]


# =========================
# SAVE MODEL
# =========================

save_model_path = os.path.join(PROJECT_ROOT, "save", "mnist_model.npz")
check_point_dir = os.path.join(PROJECT_ROOT, "save", "checkpoints")