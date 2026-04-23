from model import Network, DataLoader, load_model
from utils import *
import config


X_train, y_train, X_test, y_test = load_data(one_hot_encode=False)

train_loader = DataLoader(X_train, y_train, batch_size=config.batch_size, shuffle=True)
test_loader = DataLoader(X_test, y_test, batch_size=config.batch_size, shuffle=False)


def main():
    model = Network(config.sizes, cost='cross_entropy')
    print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
    model.train(train_loader, test_loader, epochs=config.epochs, lr=config.learning_rate, lmbda=config.lmbda)

    os.makedirs(os.path.dirname(config.save_model_path), exist_ok=True)
    model.save(config.save_model_path)
    print(f"Model đã được lưu tại: {config.save_model_path}")


if __name__ == "__main__":
    main()