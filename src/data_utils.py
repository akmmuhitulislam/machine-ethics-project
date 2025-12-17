# src/data_utils.py

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from .config import RANDOM_SEED, TEST_SIZE, VAL_SIZE, SCALER_PATH

def load_raw_data():
    """
    Loads sklearn breast cancer dataset.
    Original target: 0 = malignant, 1 = benign.
    We remap to: 1 = high-risk (malignant), 0 = low-risk (benign).
    """
    data = load_breast_cancer()
    X = data["data"]
    y = data["target"]  # 0 = malignant, 1 = benign
    y_remap = np.where(y == 0, 1, 0)
    return X, y_remap

def train_val_test_split_scaled():
    """
    Split into train, val, test and apply StandardScaler.
    Returns numpy arrays:
      X_train, y_train, X_val, y_val, X_test, y_test
    """
    X, y = load_raw_data()

    # First split off test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    # Then split temp into train and val
    val_rel = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_rel,
        random_state=RANDOM_SEED, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, SCALER_PATH)

    return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test

def load_scaled_for_inference():
    """
    Load full data, split into (dev, test) with saved scaler.
    Used after scaler has been fit and saved.
    """
    X, y = load_raw_data()

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    scaler = joblib.load(SCALER_PATH)
    X_temp_scaled = scaler.transform(X_temp)
    X_test_scaled = scaler.transform(X_test)

    return X_temp_scaled, y_temp, X_test_scaled, y_test
