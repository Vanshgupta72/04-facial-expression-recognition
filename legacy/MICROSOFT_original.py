import tensorflow as tf
import os
from tensorflow.keras import layers, models

# ----------------------------
# Settings
# ----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

BASE_PATH = r"C:\Users\HP\OneDrive\Desktop\New folder\DATA_SETS\data"
train_path = os.path.join(BASE_PATH, "train")
val_path   = os.path.join(BASE_PATH, "val")
test_path  = os.path.join(BASE_PATH, "test")

# ----------------------------
# Function to get image paths and labels
# ----------------------------
def get_image_paths_labels(base_path):
    classes = sorted(os.listdir(base_path))
    image_paths = []
    labels = []
    for idx, cls in enumerate(classes):
        cls_path = os.path.join(base_path, cls)
        if not os.path.isdir(cls_path):
            continue
        for fname in os.listdir(cls_path):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(os.path.join(cls_path, fname))
                labels.append(idx)
    return image_paths, labels, classes

# ----------------------------
# Load paths
# ----------------------------
train_paths, train_labels, class_names = get_image_paths_labels(train_path)
val_paths, val_labels, _ = get_image_paths_labels(val_path)
test_paths, test_labels, _ = get_image_paths_labels(test_path)

num_classes = len(class_names)
print("Classes:", class_names)

# ----------------------------
# Image Preprocessing
# ----------------------------
def preprocess_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = img / 255.0
    label = tf.one_hot(label, depth=num_classes)
    return img, label

# ----------------------------
# Create tf.data.Dataset
# ----------------------------
train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
train_ds = train_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
val_ds = val_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))
test_ds = test_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("✅ Dataset ready!")

# ----------------------------
# Build CNN Model
# ----------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

model.summary()

# ----------------------------
# Compile Model
# ----------------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------------------
# Train Model
# ----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ----------------------------
# Evaluate Model
# ----------------------------
test_loss, test_acc = model.evaluate(test_ds)
print("✅ Test Accuracy:", test_acc)

# ----------------------------
# Save Model
# ----------------------------
model.save("facial_expression_model.h5")
print("✅ Model saved successfully")
