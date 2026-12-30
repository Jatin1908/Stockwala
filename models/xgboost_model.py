import joblib
import xgboost as xgb
import numpy as np
import logging

# Configure logger
logger = logging.getLogger(__name__)

class XGBoostModel:
    """
    A wrapper class for XGBoost Regressor (XGBRegressor).
    """
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.05, random_state=42):
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1
        )
        logger.info("Initialized XGBoost Model.")

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Trains the XGBoost regressor.
        """
        logger.info(f"Training XGBoost model with {X_train.shape[0]} samples...")
        self.model.fit(X_train, y_train)
        logger.info("XGBoost training complete.")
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
        logger.info(f"Saving XGBoost model to {filepath}...")
        # Save using joblib or xgboost direct saving
        joblib.dump(self.model, filepath)

    def load(self, filepath: str):
        """
        Loads a trained model from disk.
        """
        logger.info(f"Loading XGBoost model from {filepath}...")
        self.model = joblib.load(filepath)
        return self
