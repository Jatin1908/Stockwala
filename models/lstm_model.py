import os
import joblib
import numpy as np
import logging

# Configure logger
logger = logging.getLogger(__name__)

# Try to import TensorFlow / Keras
TENSORFLOW_AVAILABLE = False
try:
    # Set TF logs to warning only
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TENSORFLOW_AVAILABLE = True
    logger.info("TensorFlow successfully imported. LSTM model will use native Deep Learning.")
except ImportError:
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    logger.warning("TensorFlow/Keras is not installed or not compatible with this environment. "
                   "Gracefully falling back to scikit-learn's MLPRegressor (Neural Network).")

class LSTMModel:
    """
    A sequence prediction wrapper that builds a native Keras LSTM network
    if TensorFlow is available, and falls back to an MLPRegressor otherwise.
    """
    def __init__(self, epochs=20, batch_size=32):
        self.epochs = epochs
        self.batch_size = batch_size
        self.is_fallback = not TENSORFLOW_AVAILABLE
        self.model = None
        
        if self.is_fallback:
            # Fallback Neural Network (MLP) with target scaling for fast, accurate convergence
            base_mlp = MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation='relu',
                solver='adam',
                learning_rate_init=0.005,
                alpha=0.01,
                max_iter=1000,
                early_stopping=True,
                random_state=42
            )
            self.model = TransformedTargetRegressor(
                regressor=base_mlp,
                transformer=StandardScaler()
            )
            logger.info("Initialized Neural Network Fallback Model (MLP).")
        else:
            # Model will be compiled dynamically during training based on features size
            logger.info("Initialized LSTM Deep Learning wrapper (Awaiting training compilation).")

    def _build_lstm_model(self, input_shape):
        """
        Builds a Keras sequential model with LSTM, Dropout, and Dense layers.
        """
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Trains either the LSTM model or the Fallback MLP model.
        """
        logger.info(f"Training Neural Network/LSTM model. Fallback active: {self.is_fallback}")
        
        if self.is_fallback:
            logger.info("Training MLP Regressor...")
            self.model.fit(X_train, y_train)
            logger.info("MLP Regressor training complete.")
        else:
            # Reshape inputs to 3D for LSTM: (samples, timesteps, features)
            # We treat the input row as a sequence of length 1 (1 timestep)
            X_train_reshaped = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
            
            logger.info(f"Compiling LSTM model with input shape {X_train_reshaped.shape[1:]}...")
            self.model = self._build_lstm_model(X_train_reshaped.shape[1:])
            
            logger.info("Training LSTM network...")
            self.model.fit(
                X_train_reshaped, 
                y_train, 
                epochs=self.epochs, 
                batch_size=self.batch_size, 
                verbose=0
            )
            logger.info("LSTM network training complete.")
            
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generates prediction output. Reshapes input to 3D if native LSTM is active.
        """
        if self.is_fallback:
            return self.model.predict(X)
        else:
            # Reshape input to 3D: (samples, 1, features)
            X_reshaped = np.reshape(X, (X.shape[0], 1, X.shape[1]))
            predictions = self.model.predict(X_reshaped)
            return predictions.flatten()

    def save(self, filepath: str):
        """
        Saves the model to the target filepath.
        - Fallback: saves as joblib pickle.
        - Native: saves as Keras h5 model.
        """
        logger.info(f"Saving Deep Learning model to {filepath}...")
        if self.is_fallback:
            # Use joblib
            joblib.dump(self.model, filepath)
        else:
            # Keras native save (h5 format or keras zip format)
            # If path doesn't end in .h5, append it or use native keras saving
            self.model.save(filepath)

    def load(self, filepath: str):
        """
        Loads the model from the target filepath.
        """
        logger.info(f"Loading Deep Learning model from {filepath}...")
        if self.is_fallback:
            self.model = joblib.load(filepath)
        else:
            self.model = load_model(filepath)
        return self
