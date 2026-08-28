import tensorflow as tf
from tensorflow.keras import layers, models  # type: ignore[reportMissingModuleSource]
import os

# ==========================================
# 1. Load MNIST Dataset
# ==========================================

print("Loading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Training data:", x_train.shape)
print("Testing data :", x_test.shape)


# ==========================================
# 2. Normalize Images
# ==========================================

# Pixel values:
# 0   = black
# 255 = white
#
# Convert them to:
# 0.0 - 1.0

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0


# ==========================================
# 3. Add Channel Dimension
# ==========================================

# Before:
# (60000, 28, 28)
#
# After:
# (60000, 28, 28, 1)

x_train = x_train[..., tf.newaxis]
x_test = x_test[..., tf.newaxis]

print("After preprocessing:")
print("x_train:", x_train.shape)
print("x_test :", x_test.shape)


# ==========================================
# 4. Create CNN Model
# ==========================================

model = models.Sequential([

    # Input
    layers.Input(shape=(28, 28, 1)),

    # First Convolution
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # Second Convolution
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # Third Convolution
    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    # Convert feature maps to vector
    layers.Flatten(),

    # Fully Connected Layer
    layers.Dense(
        128,
        activation="relu"
    ),

    # Prevent overfitting
    layers.Dropout(0.3),

    # 10 digits: 0-9
    layers.Dense(
        10,
        activation="softmax"
    )
])


# ==========================================
# 5. Compile Model
# ==========================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


# ==========================================
# 6. Show Model Architecture
# ==========================================

print("\nModel Summary:")
model.summary()


# ==========================================
# 7. Train Model
# ==========================================

print("\nStarting training...")

history = model.fit(

    x_train,
    y_train,

    epochs=10,

    batch_size=128,

    validation_split=0.1,

    verbose=1
)


# ==========================================
# 8. Evaluate Model
# ==========================================

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\n===================================")
print("        MODEL RESULTS")
print("===================================")

print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

print("===================================")


# ==========================================
# 9. Save Model
# ==========================================

MODEL_PATH = "mnist_model.keras"

model.save(MODEL_PATH)

print(f"\nModel saved successfully!")
print(f"Location: {os.path.abspath(MODEL_PATH)}")


# ==========================================
# 10. Test One Prediction
# ==========================================

print("\nTesting one sample...")

sample = x_test[0:1]

prediction = model.predict(
    sample,
    verbose=0
)

predicted_digit = prediction.argmax(axis=1)[0]
confidence = prediction.max() * 100

actual_digit = y_test[0]

print("-----------------------------------")
print(f"Actual Digit    : {actual_digit}")
print(f"Predicted Digit : {predicted_digit}")
print(f"Confidence      : {confidence:.2f}%")
print("-----------------------------------")

print("\nTraining completed successfully! ✅")