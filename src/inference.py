"""Pure validation helpers for classifier inference."""
import math


def validate_class_names(class_names):
    """Require a non-empty list of unique, non-empty class labels."""
    if not isinstance(class_names, list) or len(class_names) < 2:
        raise ValueError("Class metadata must be a list containing at least two labels.")
    if any(not isinstance(name, str) or not name.strip() for name in class_names):
        raise ValueError("Class labels must be non-empty strings.")
    if len(set(class_names)) != len(class_names):
        raise ValueError("Class labels must be unique.")
    return class_names


def select_prediction(class_names, probabilities):
    """Validate a softmax vector and return its label and confidence."""
    validate_class_names(class_names)
    if not isinstance(probabilities, (list, tuple)):
        try:
            probabilities = probabilities.tolist()
        except AttributeError as exc:
            raise ValueError("Model probabilities must be a one-dimensional sequence.") from exc
    if len(probabilities) != len(class_names):
        raise ValueError("Model output size does not match the saved class metadata.")
    values = []
    for value in probabilities:
        if isinstance(value, bool):
            raise ValueError("Model probabilities must be finite numbers between 0 and 1.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Model probabilities must be finite numbers between 0 and 1.") from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError("Model probabilities must be finite numbers between 0 and 1.")
        values.append(number)
    if not math.isclose(sum(values), 1.0, rel_tol=1e-3, abs_tol=1e-3):
        raise ValueError("Model probabilities must sum to approximately 1.")
    index = max(range(len(values)), key=values.__getitem__)
    return class_names[index], values[index]
