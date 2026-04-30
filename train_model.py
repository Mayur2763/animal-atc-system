import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ================= SETTINGS =================
img_size = 224
batch_size = 16
epochs = 10

# ================= DATA =================
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    "dataset_breed/train",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical"
)

val_data = val_gen.flow_from_directory(
    "dataset_breed/valid",
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical"
)

# ================= MODEL =================
model = tf.keras.models.Sequential([

    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(train_data.num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ================= TRAIN =================
print("Training started... 🚀")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=epochs
)

# ================= SAVE =================
model.save("breed_model.h5")
print("Model saved as breed_model.h5 ✅")

# ================= SAVE CLASS NAMES =================
import json

with open("classes.json", "w") as f:
    json.dump(train_data.class_indices, f)

print("Class labels saved ✅")