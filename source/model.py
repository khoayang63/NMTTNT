import numpy as np
import config
import os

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
    def __init__(self, sizes: list, cost="cross_entropy"):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.randn(1, y) for y in sizes[1:]]
        self.weights = [np.random.randn(x, y) / np.sqrt(x) for x, y in zip(sizes[:-1], sizes[1:])]
        self.cost = Loss(cost)

    def train(self, train_loader, test_loader, epochs, lr, lmbda=0.0):
        n = train_loader.n_samples
        best_test_accuracy = 0.0

        for epoch in range(1,epochs+1):
            train_loss, train_total, train_correct = self.train_epoch(train_loader, lr, lmbda, n)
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

    def train_epoch(self, train_loader, lr, lmbda, n):
        total_loss = 0.0
        total = 0
        total_correct = 0

        for x_batch, y_batch in train_loader:
            predictions = self.feed_forward(x_batch)
            loss = self.cost(predictions, y_batch)
            total_loss += loss

            self.update_mini_batch(x_batch, y_batch, lr, lmbda, n)

            total += y_batch.shape[0]
            if self.cost.loss_type == 'mse': total_correct += np.sum(np.argmax(predictions, axis=1) == np.argmax(y_batch, axis=1))
            else: total_correct += np.sum(np.argmax(predictions, axis=1) == y_batch)

        return total_loss, total, total_correct
    
    def update_mini_batch(self, x_batch, y_batch, lr, lmbda, n):
        nabla_b, nabla_w = self.backward(x_batch, y_batch)

        self.weights = [(1 - lr * lmbda / n) * w - lr * nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - lr * nb for b, nb in zip(self.biases, nabla_b)]

    def backward(self, x, y):

        batch_size = x.shape[0]

        activations = [x]
        zs = []

        A = x

        # ===== FORWARD =====
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ W + b
            zs.append(Z)

            # Nếu là layer cuối
            if i == len(self.weights) - 1:
                if self.cost.loss_type == "mse":
                    A = sigmoid(Z)
                elif self.cost.loss_type == "cross_entropy":
                    A = Z   # logits, chưa qua softmax
            else:
                A = sigmoid(Z)

            activations.append(A)

        nabla_w = [None] * len(self.weights)
        nabla_b = [None] * len(self.biases)


        if self.cost.loss_type == "mse":
            # loss đã lưu y_pred bên trong
            delta = self.cost.delta(zs[-1])  # đã gồm sigmoid_prime

        elif self.cost.loss_type == "cross_entropy":
            delta = self.cost.delta()  # = softmax - y

        # ===== OUTPUT GRAD =====
        nabla_w[-1] = activations[-2].T @ delta
        nabla_b[-1] = np.sum(delta, axis=0, keepdims=True)

        # ===== HIDDEN LAYERS =====
        for l in range(2, len(self.weights) + 1):
            Z = zs[-l]
            sp = sigmoid_prime(Z)

            delta = (delta @ self.weights[-l + 1].T) * sp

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


    def feed_forward(self, x):
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = x @ w + b

            if i == len(self.weights) - 1:
                # if loss is cross_entropy, output layer is logits
                if self.cost.loss_type == "mse":
                    x = sigmoid(z)
                else: x = z
            else:
                x = sigmoid(z)

        return x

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

