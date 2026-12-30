import joblib
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import logging

# Configure logger
logger = logging.getLogger(__name__)

class RandomForestModel:
    """
    A wrapper class for scikit-learn's RandomForestRegressor.
    """
    def __init__(self, n_estimators=100, max_depth=10, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators, 
            max_depth=max_depth, 
            random_state=random_state,
            n_jobs=-1
        )
        logger.info("Initialized Random Forest Model.")

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Trains the Random Forest regressor.
        """
        logger.info(f"Training Random Forest model with {X_train.shape[0]} samples...")
        self.model.fit(X_train, y_train)
        logger.info("Random Forest training complete.")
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
        logger.info(f"Saving Random Forest model to {filepath}...")
        joblib.dump(self.model, filepath)

    def load(self, filepath: str):
        """
        Loads a trained model from disk.
        """
        logger.info(f"Loading Random Forest model from {filepath}...")
        self.model = joblib.load(filepath)
        return self
