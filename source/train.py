import os
from model import Network, DataLoader, load_model
from utils import *
import config


X_train, y_train, X_test, y_test = load_data(one_hot_encode=False)

train_loader = DataLoader(X_train, y_train, batch_size=config.batch_size, shuffle=True)
test_loader = DataLoader(X_test, y_test, batch_size=config.batch_size, shuffle=False)


def main():
    model = Network(
        config.sizes,
        cost='cross_entropy',
        use_l1=config.use_l1,
        l1_lambda=config.l1_lambda,
        use_l2=config.use_l2,
        l2_lambda=config.lmbda,
        use_dropout=config.use_dropout,
        dropout_rates=config.dropout_rates,
    )
    print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
    model.train(train_loader, test_loader, epochs=config.epochs, lr=config.learning_rate)

    os.makedirs(os.path.dirname(config.save_model_path), exist_ok=True)


if __name__ == "__main__":
    main()