import numpy as np
import config
import os
from regularization import l1_regularization_gradient, l2_regularization_gradient, regularization_loss
from dropout import create_dropout_mask

class DataLoader:
    def __init__(self, x, y, batch_size=32, shuffle=True):
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_samples = x.shape[0]

    def __iter__(self):
        # Tạo index
        self.indices = np.arange(self.n_samples)

        if self.shuffle:
            np.random.shuffle(self.indices)

        self.current = 0
        return self

    def __next__(self):
        if self.current >= self.n_samples:
            raise StopIteration

        batch_indices = self.indices[self.current:self.current + self.batch_size]

        batch_x = self.x[batch_indices]
        batch_y = self.y[batch_indices]

        self.current += self.batch_size

        return batch_x, batch_y

class Loss:
    def __init__(self, loss_type="mse"):
        self.loss_type = loss_type

    def __call__(self, y_pred, y_true):
        """
        y_pred:
            - MSE: giá trị dự đoán
            - CE: logits (chưa qua softmax)
        y_true:
            - MSE: cùng shape với y_pred
            - CE: label dạng số (0-9)
        """
        self.y_pred = y_pred
        self.y_true = y_true

        if self.loss_type == "mse":
            loss = 0.5 * np.sum((y_pred - y_true) ** 2) / y_pred.shape[0]
            return loss

        elif self.loss_type == "cross_entropy":
            # Softmax ổn định số học
            exp = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
            self.probs = exp / np.sum(exp, axis=1, keepdims=True)

            n = y_pred.shape[0]
            log_likelihood = -np.log(self.probs[np.arange(n), y_true])
            return np.mean(log_likelihood)

        else:
            raise ValueError("Unknown loss type")

    def delta(self, z=None):
        """
        Trả về gradient dL/dy_pred
        """
        if self.loss_type == "mse":
            return (self.y_pred - self.y_true)  / self.y_pred.shape[0] * sigmoid_prime(z)

        elif self.loss_type == "cross_entropy":
            n = self.y_pred.shape[0]
            grad = self.probs.copy()
            grad[np.arange(n), self.y_true] -= 1
            return grad / n

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1 - s)

class Network:
    def __init__(
        self,
        sizes: list,
        cost="cross_entropy",
        use_l1=False,
        l1_lambda=0.0,
        use_l2=False,
        l2_lambda=0.0,
        use_dropout=False,
        dropout_rates=None,
    ):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(1, y) for y in sizes[1:]]
        self.weights = [np.random.randn(x, y) / np.sqrt(x) for x, y in zip(sizes[:-1], sizes[1:])]
        self.cost = Loss(cost)

        self.use_l1 = use_l1
        self.l1_lambda = l1_lambda
        self.use_l2 = use_l2
        self.l2_lambda = l2_lambda
        self.use_dropout = use_dropout

        if dropout_rates is None:
            self.dropout_rates = [0.0] * (len(sizes) - 2)
        else:
            self.dropout_rates = dropout_rates

        if len(self.dropout_rates) != len(sizes) - 2:
            raise ValueError("dropout_rates length must match number of hidden layers")

        self.dropout_masks = []

    def train(self, train_loader, test_loader, epochs, lr, lmbda=0.0):
        n = train_loader.n_samples
        best_test_accuracy = 0.0

        for epoch in range(1,epochs+1):
            train_loss, train_total, train_correct = self.train_epoch(train_loader, lr, n)
            print(f"Epoch {epoch}:")
            print(f"Train_loss: {train_loss:.4f}, Train_accuracy: {train_correct*100/train_total:.2f}%")

            test_loss, test_total, test_correct = self.evaluate(test_loader)
            test_accuracy = test_correct / test_total
            if test_accuracy > best_test_accuracy:
                best_test_accuracy = test_accuracy
                os.makedirs(os.path.dirname(config.save_model_path), exist_ok=True)
                self.save(config.save_model_path)

            print(f"Test_loss: {test_loss:.4f}, Test_accuracy: {test_accuracy*100:.2f}%")
            if epoch % config.save_every_epochs == 0:
                os.makedirs(config.check_point_dir, exist_ok=True)
                self.save(os.path.join(config.check_point_dir, f"checkpoint_epoch_{epoch}.npz"))
            print("-" * 30)

        print(f"Best Test Accuracy: {best_test_accuracy*100:.2f}%")

    def train_epoch(self, train_loader, lr, n):
        total_loss = 0.0
        total = 0
        total_correct = 0

        for x_batch, y_batch in train_loader:
            predictions = self.feed_forward(x_batch)
            loss = self.cost(predictions, y_batch)
            if self.use_l1 or self.use_l2:
                loss += regularization_loss(
                    self.weights,
                    self.l1_lambda if self.use_l1 else 0.0,
                    self.l2_lambda if self.use_l2 else 0.0,
                    n,
                )
            total_loss += loss

            self.update_mini_batch(x_batch, y_batch, lr, n)

            total += y_batch.shape[0]
            if self.cost.loss_type == 'mse':
                total_correct += np.sum(np.argmax(predictions, axis=1) == np.argmax(y_batch, axis=1))
            else:
                total_correct += np.sum(np.argmax(predictions, axis=1) == y_batch)

        return total_loss, total, total_correct
    
    def update_mini_batch(self, x_batch, y_batch, lr, n):
        nabla_b, nabla_w = self.backward(x_batch, y_batch)

        l1_grads = l1_regularization_gradient(self.weights, self.l1_lambda if self.use_l1 else 0.0, n)
        l2_grads = l2_regularization_gradient(self.weights, self.l2_lambda if self.use_l2 else 0.0, n)

        self.weights = [
            w - lr * (nw + l1g + l2g)
            for w, nw, l1g, l2g in zip(self.weights, nabla_w, l1_grads, l2_grads)
        ]
        self.biases = [b - lr * nb for b, nb in zip(self.biases, nabla_b)]

    def forward_pass(self, x, training=False):
        activations = [x]
        zs = []
        dropout_masks = []

        A = x
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ W + b
            zs.append(Z)

            if i == len(self.weights) - 1:
                if self.cost.loss_type == "mse":
                    A = sigmoid(Z)
                elif self.cost.loss_type == "cross_entropy":
                    A = Z
            else:
                A = sigmoid(Z)
                if training and self.use_dropout and self.dropout_rates[i] > 0.0:
                    mask = create_dropout_mask(A.shape, self.dropout_rates[i])
                    if mask is not None:
                        A *= mask
                else:
                    mask = None
                dropout_masks.append(mask)

            activations.append(A)

        return activations, zs, dropout_masks

    def backward(self, x, y):
        batch_size = x.shape[0]

        activations, zs, dropout_masks = self.forward_pass(x, training=True)

        nabla_w = [None] * len(self.weights)
        nabla_b = [None] * len(self.biases)

        if self.cost.loss_type == "mse":
            delta = self.cost.delta(zs[-1])
        elif self.cost.loss_type == "cross_entropy":
            delta = self.cost.delta()

        nabla_w[-1] = activations[-2].T @ delta
        nabla_b[-1] = np.sum(delta, axis=0, keepdims=True)

        for l in range(2, len(self.weights) + 1):
            Z = zs[-l]
            sp = sigmoid_prime(Z)

            delta = (delta @ self.weights[-l + 1].T) * sp
            if self.use_dropout:
                mask = dropout_masks[-l + 1]
                if mask is not None:
                    delta *= mask

            nabla_w[-l] = activations[-l - 1].T @ delta
            nabla_b[-l] = np.sum(delta, axis=0, keepdims=True)

        return nabla_b, nabla_w

    def evaluate(self, test_loader):
        total_loss = 0.0
        total = 0
        total_correct = 0

        for x_batch, y_batch in test_loader:
            predictions = self.feed_forward(x_batch)
            loss = self.cost(predictions, y_batch)
            total_loss += loss

            total += y_batch.shape[0]
            if self.cost.loss_type == 'mse': total_correct += np.sum(np.argmax(predictions, axis=1) == np.argmax(y_batch, axis=1))
            else: total_correct += np.sum(np.argmax(predictions, axis=1) == y_batch)

        return total_loss, total, total_correct


    def feed_forward(self, x, training=False):
        activations, _, _ = self.forward_pass(x, training=training)
        return activations[-1]

    def save(self, path): #save_model(net, "mnist_model.npz")
        save_dict = {}
        save_dict['sizes'] = self.sizes
        save_dict['cost'] = self.cost.loss_type
        for i, w in enumerate(self.weights):
            save_dict[f"w{i}"] = w

        for i, b in enumerate(self.biases):
            save_dict[f"b{i}"] = b

        np.savez(path, **save_dict)

def load_model(path):
    data = np.load(path, allow_pickle=True)

    sizes = data['sizes'].tolist()
    cost = str(data['cost'])
    model = Network(sizes, cost)

    model.weights = [data[f"w{i}"] for i in range(len(model.weights))]
    model.biases = [data[f"b{i}"] for i in range(len(model.biases))]
    return model

