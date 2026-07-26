# ==========================================================
# MNIST Handwritten Digit Classification using TensorFlow
# Includes:
#   ✔ Load MNIST Dataset
#   ✔ Build Neural Network
#   ✔ Train Model
#   ✔ Evaluate Model
#   ✔ Accuracy & Loss Graphs
#   ✔ Show Sample Predictions
#   ✔ Confusion Matrix
#   ✔ Save Model
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ----------------------------------------------------------
# Load MNIST Dataset
# ----------------------------------------------------------

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training Images:", x_train.shape)
print("Testing Images :", x_test.shape)

# ----------------------------------------------------------
# Normalize Images
# ----------------------------------------------------------

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Keep original labels for confusion matrix
y_train_original = y_train.copy()
y_test_original = y_test.copy()

# One-hot encode labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# ----------------------------------------------------------
# Build Neural Network
# ----------------------------------------------------------


# Reshape images for CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128, activation='relu'),

    Dense(10, activation='sigmoid')
])

# ----------------------------------------------------------
# Compile Model
# ----------------------------------------------------------

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------------------------------------------------
# Model Summary
# ----------------------------------------------------------

print("\nModel Summary:\n")
model.summary()

# ----------------------------------------------------------
# Train Model
# ----------------------------------------------------------
early_stop = EarlyStopping(
    monitor='val_loss',      # Watch validation loss
    patience=3,              # Wait 3 epochs before stopping
    restore_best_weights=True
)

history = model.fit(
    x_train,
    y_train,
    epochs=20,
    validation_split=0.1,
    batch_size=32,
    callbacks=[early_stop]
)
# ----------------------------------------------------------
# Evaluate Model
# ----------------------------------------------------------

loss, accuracy = model.evaluate(x_test, y_test)

print("\n===========================")
print(f"Test Accuracy : {accuracy*100:.2f}%")
print(f"Test Loss     : {loss:.4f}")
print("===========================\n")

# ----------------------------------------------------------
# Plot Accuracy & Loss
# ----------------------------------------------------------

plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], linewidth=2)
plt.plot(history.history['val_accuracy'], linewidth=2)
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train","Validation"])

# Loss
plt.subplot(1,2,2)
plt.plot(history.history['loss'], linewidth=2)
plt.plot(history.history['val_loss'], linewidth=2)
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train","Validation"])

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# Predict Test Images
# ----------------------------------------------------------

predictions = model.predict(x_test)
predicted_labels = np.argmax(predictions, axis=1)

# ----------------------------------------------------------
# Display 10 Sample Predictions
# ----------------------------------------------------------

plt.figure(figsize=(14,6))

for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i], cmap='gray')
    plt.title(
        f"Pred: {predicted_labels[i]}\nTrue: {y_test_original[i]}"
    )
    plt.axis('off')

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# Show One Random Prediction
# ----------------------------------------------------------

random_index = np.random.randint(0, len(x_test))

plt.figure(figsize=(4,4))
plt.imshow(x_test[random_index], cmap='gray')
plt.title(
    f"Prediction: {predicted_labels[random_index]}\nActual: {y_test_original[random_index]}"
)
plt.axis("off")
plt.show()

# ----------------------------------------------------------
# Confusion Matrix
# ----------------------------------------------------------

cm = confusion_matrix(y_test_original, predicted_labels)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

fig, ax = plt.subplots(figsize=(8,8))
disp.plot(cmap="Blues", ax=ax)
plt.title("Confusion Matrix")
plt.show()

# ----------------------------------------------------------
# Predict Any Single Image
# ----------------------------------------------------------

index = 25

sample = x_test[index].reshape(1,28,28)

prediction = model.predict(sample)

print("Actual Digit    :", y_test_original[index])
print("Predicted Digit :", np.argmax(prediction))

# ----------------------------------------------------------
# Save Model
# ----------------------------------------------------------

model.save("mnist_digit_classifier.keras")

print("\nModel saved as 'mnist_digit_classifier.keras'")