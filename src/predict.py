"""Predict the expression class for one image."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

from .config import DEFAULT_MODEL_PATH, CLASS_NAMES_PATH, IMAGE_SIZE

def predict_image(image_path, model_path=DEFAULT_MODEL_PATH, class_names_path=CLASS_NAMES_PATH):
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    model = tf.keras.models.load_model(model_path)
    class_names = json.loads(Path(class_names_path).read_text(encoding="utf-8"))
    raw = tf.io.read_file(str(image_path))
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
    image = tf.cast(image, tf.float32) / 255.0
    probabilities = model.predict(tf.expand_dims(image, axis=0), verbose=0)[0]
    index = int(np.argmax(probabilities))
    return class_names[index], float(probabilities[index])

def main():
    parser = argparse.ArgumentParser(description="Predict a facial expression from an image.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--classes", type=Path, default=CLASS_NAMES_PATH)
    args = parser.parse_args()
    label, confidence = predict_image(args.image, args.model, args.classes)
    print(f"Predicted expression: {label}")
    print(f"Model confidence: {confidence:.2%}")
    print("Note: This is an image-classification estimate, not a reliable measure of a person's internal emotional state.")

if __name__ == "__main__":
    main()
