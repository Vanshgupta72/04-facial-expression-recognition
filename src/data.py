"""Dataset discovery, class validation and TensorFlow input pipelines."""
from pathlib import Path
from .config import DATA_DIR, IMAGE_SIZE, BATCH_SIZE, SEED, SUPPORTED_EXTENSIONS

SPLITS = ("train", "val", "test")

def discover_split(split_dir):
    """Return sorted class names and image paths per class."""
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split directory does not exist: {split_dir}")
    class_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {split_dir}")
    classes = [p.name for p in class_dirs]
    files_by_class = {}
    for class_dir in class_dirs:
        files = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            raise ValueError(f"Class '{class_dir.name}' contains no supported images in {split_dir}")
        files_by_class[class_dir.name] = files
    return classes, files_by_class

def validate_dataset(data_dir=DATA_DIR):
    """Validate train/val/test folders and return shared class mapping and counts."""
    data_dir = Path(data_dir)
    discovered = {}
    for split in SPLITS:
        classes, files = discover_split(data_dir / split)
        discovered[split] = (classes, files)

    train_classes = discovered["train"][0]
    expected = set(train_classes)
    if len(train_classes) < 2:
        raise ValueError("At least two expression classes are required.")
    for split in ("val", "test"):
        actual = set(discovered[split][0])
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"Class folders in '{split}' must match train. Missing: {missing}; extra: {extra}"
            )

    summary = {
        split: {name: len(files[name]) for name in train_classes}
        for split, (_, files) in discovered.items()
    }
    return train_classes, summary

def build_datasets(data_dir=DATA_DIR, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, seed=SEED):
    """Create tf.data datasets. TensorFlow is imported only when this is called."""
    import tensorflow as tf

    class_names, summary = validate_dataset(data_dir)
    class_to_index = {name: idx for idx, name in enumerate(class_names)}

    def make_split(split, training=False):
        paths, labels = [], []
        _, files_by_class = discover_split(Path(data_dir) / split)
        for class_name in class_names:
            for path in files_by_class[class_name]:
                paths.append(str(path))
                labels.append(class_to_index[class_name])

        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

        def decode_image(path, label):
            image_bytes = tf.io.read_file(path)
            # decode_image handles JPEG, PNG, BMP and GIF; force RGB channels.
            image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            image = tf.image.resize(image, image_size, antialias=True)
            image = tf.cast(image, tf.float32) / 255.0
            label = tf.cast(label, tf.int32)
            return image, label

        dataset = dataset.map(decode_image, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            dataset = dataset.shuffle(
                buffer_size=min(len(paths), 2000), seed=seed, reshuffle_each_iteration=True
            )
        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return dataset

    datasets = {
        "train": make_split("train", training=True),
        "val": make_split("val"),
        "test": make_split("test"),
    }
    return datasets, class_names, summary
