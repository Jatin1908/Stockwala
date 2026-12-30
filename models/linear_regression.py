import joblib
from sklearn.linear_model import LinearRegression
import numpy as np
import logging

# Configure logger
logger = logging.getLogger(__name__)

class LinearRegressionModel:
    """
    A wrapper class for scikit-learn's Linear Regression Regressor.
    """
    def __init__(self):
        self.model = LinearRegression()
        logger.info("Initialized Linear Regression Model.")

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Trains the Linear Regression model.
        """
        logger.info(f"Training Linear Regression model with {X_train.shape[0]} samples...")
        self.model.fit(X_train, y_train)
        logger.info("Linear Regression training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generates predictions for given input features.
        """
        return self.model.predict(X)

    def save(self, filepath: str):
        """
        Saves the trained model to disk.
        """
        logger.info(f"Saving Linear Regression model to {filepath}...")
        joblib.dump(self.model, filepath)

    def load(self, filepath: str):
        """
        Loads a trained model from disk.
        """
        logger.info(f"Loading Linear Regression model from {filepath}...")
        self.model = joblib.load(filepath)
        return self
