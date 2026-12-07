import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

MODEL_PATH = "mnist_cnn_model.keras"


def build_model() -> models.Sequential:
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_and_save(model_path: str = MODEL_PATH):
    print("Načítám dataset MNIST...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    X_train = X_train.reshape((-1, 28, 28, 1)).astype("float32") / 255.0
    X_test = X_test.reshape((-1, 28, 28, 1)).astype("float32") / 255.0

    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    model = build_model()

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

    print("Spouštím trénování modelu...")
    model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        callbacks=[early_stop]
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Testovací přesnost: {test_acc:.4f} (Ztráta: {test_loss:.4f})")

    model.save(model_path)
    print(f"Model byl úspěšně uložen do '{model_path}'.")
    return model


if __name__ == "__main__":
    train_and_save()
