"""Predict the expression class for one image."""
import argparse
import json
from pathlib import Path

from .config import DEFAULT_MODEL_PATH, CLASS_NAMES_PATH, IMAGE_SIZE
from .inference import select_prediction, validate_class_names


def predict_image(image_path, model_path=DEFAULT_MODEL_PATH, class_names_path=CLASS_NAMES_PATH):
    # Keep TensorFlow lazy so metadata validation can be tested without installing it.
    import tensorflow as tf

    image_path = Path(image_path)
    model_path = Path(model_path)
    class_names_path = Path(class_names_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}. Run training first.")
    if not class_names_path.is_file():
        raise FileNotFoundError(f"Class metadata not found: {class_names_path}. Run training first.")

    class_names = validate_class_names(
        json.loads(class_names_path.read_text(encoding="utf-8"))
    )
    model = tf.keras.models.load_model(model_path)
    raw = tf.io.read_file(str(image_path))
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE, antialias=True)
    image = tf.cast(image, tf.float32) / 255.0
    probabilities = model.predict(tf.expand_dims(image, axis=0), verbose=0)[0]
    return select_prediction(class_names, probabilities)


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
