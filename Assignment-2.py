'''
Problem Statement:
    - Build a Fully Connected Feedforward Neural Network (FCFNN) to approximate
      the function f(x) = 5x^2 + 10x - 2
    - Train the FCFNN on generated data
    - Plot the original f(x) and the predicted f(x)
'''

# ======================= Imports ============================
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
import numpy as np
import matplotlib.pyplot as plt

# ======================= Main Execution Flow ============================
def main():
    # Build the neural network model
    model = build_model()

    # Compile the model with Adam optimizer and Mean Squared Error loss
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    # Generate and split the dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_datasets()

    # Train the model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100, batch_size=64, verbose=1
    )

    # Predict on the test set
    y_test_pred = model.predict(X_test)

    # Plot the true vs predicted values for the test set
    plt.figure(figsize=(8, 6))
    plt.scatter(X_test, y_test, label="True Values", alpha=0.6)
    plt.scatter(X_test, y_test_pred, label="Predicted Values", alpha=0.6)
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("True vs Predicted f(x) on Test Set")
    plt.show()

    # Evaluate model performance on the test set
    test_mse, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print("Test MSE:", test_mse)
    print("Test MAE:", test_mae)

# ======================= Model Construction ============================
def build_model():
    # Input layer for one feature (x)
    inputs = Input(shape=(1,))
    # Hidden layers
    dense1 = Dense(64, activation='relu')(inputs)
    dense2 = Dense(64, activation='relu')(dense1)
    dense3 = Dense(32, activation='relu')(dense2)
    # Output layer for regression
    outputs = Dense(1)(dense3)

    model = Model(inputs, outputs)
    model.summary()
    return model

# ======================= Polynomial Function ============================
def polynomial_function(x):
    """Computes the target polynomial: f(x) = 5x^2 + 10x - 2"""
    return 5 * x**2 + 10 * x - 2

# ======================= Data Generation ============================
def generate_data(num_samples=10000):
    """Generates random x values and computes corresponding y values using the polynomial."""
    x = np.random.uniform(low=-10, high=10, size=num_samples)
    y = polynomial_function(x)
    return x, y

# ======================= Data Splitting ============================
def prepare_datasets():
    """Generates data and splits it into training, validation, and test sets."""
    x, y = generate_data()
    total_samples = len(x)
    shuffled_indices = np.random.permutation(total_samples)
    x, y = x[shuffled_indices], y[shuffled_indices]

    # Reshape for Keras (samples, features)
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)

    # Split: 70% train, 10% validation, 20% test
    train_end = int(total_samples * 0.7)
    val_end = int(total_samples * 0.8)

    X_train = x[:train_end]
    y_train = y[:train_end]
    X_val = x[train_end:val_end]
    y_val = y[train_end:val_end]
    X_test = x[val_end:]
    y_test = y[val_end:]

    print(f'Total samples: {total_samples}, Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}')

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

# ======================= Entry Point ============================
if __name__ == '__main__':
    main()