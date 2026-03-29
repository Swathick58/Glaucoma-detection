import tensorflow as tf
from tensorflow.keras import layers, models
import os

IMG_SIZE = 224
BATCH_SIZE = 32

# Load dataset
train_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/train",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/val",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

# 🔍 Check class order
class_names = train_data.class_names
print("Classes:", class_names)

# 🔥 Count images per class
train_dir = "dataset/train"
class_counts = {}

for class_name in class_names:
    class_path = os.path.join(train_dir, class_name)
    class_counts[class_name] = len(os.listdir(class_path))

print("Class counts:", class_counts)

# 🔥 Compute class weights automatically
total = sum(class_counts.values())
class_weight = {}

for i, class_name in enumerate(class_names):
    class_weight[i] = total / (2 * class_counts[class_name])

print("Class weights:", class_weight)

# 🔥 Data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# 🔥 CNN model
model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255, input_shape=(224, 224, 3)),

    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(256, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(1, activation='sigmoid')
])

# 🔥 Compile
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

# 🔥 Train
model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    class_weight=class_weight
)

# Save model
model.save("glaucoma_model.h5")

print("✅ Model trained and saved!")