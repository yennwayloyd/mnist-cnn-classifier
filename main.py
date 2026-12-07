import os
import tensorflow as tf
from train import train_and_save, MODEL_PATH
from drawapp import DrawApp


def main():
    if os.path.exists(MODEL_PATH):
        print(f"Načítám uložený model z '{MODEL_PATH}'...")
        model = tf.keras.models.load_model(MODEL_PATH)
    else:
        print("Uložený model nenalezen. Spouštím trénování...")
        model = train_and_save(MODEL_PATH)

    DrawApp(model)


if __name__ == "__main__":
    main()
