import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Sequential

# Dataset path
dataset = "AI_LAB_dataset"

# Load dataset
train = image_dataset_from_directory(
    dataset,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

test = image_dataset_from_directory(
    dataset,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

# Class names
classes = train.class_names
print("Classes:", classes)

# Pretrained model
base = MobileNetV2(weights="imagenet",
                   include_top=False,
                   input_shape=(224,224,3))

base.trainable = False

# Build model
model = Sequential([
    base,
    GlobalAveragePooling2D(),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train
history = model.fit(train, validation_data=test, epochs=5)

# Evaluate
loss, acc = model.evaluate(test)
print(f"Accuracy: {acc*100:.2f}%")

# Accuracy Graph
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# Show Predictions
images, labels = next(iter(test))
pred = model.predict(images)

plt.figure(figsize=(10,10))

for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(images[i].numpy().astype("uint8"))

    predicted = classes[int(pred[i] > 0.5)]
    actual = classes[int(labels[i])]

    plt.title(f"P: {predicted}\nA: {actual}")
    plt.axis("off")

plt.tight_layout()
plt.show()