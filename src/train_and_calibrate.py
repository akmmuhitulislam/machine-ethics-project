# src/train_and_calibrate.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import numpy as np

from .data_utils import train_val_test_split_scaled
from .model import MLPClassifier, PlattCalibrator
from .config import (
    RANDOM_SEED, BATCH_SIZE, LR, EPOCHS,
    MODEL_PATH, CALIBRATOR_PATH,
)

def set_seed(seed):
    import random
    import numpy as np
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_mlp():
    set_seed(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split_scaled()
    input_dim = X_train.shape[1]

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t   = torch.tensor(X_val, dtype=torch.float32)
    y_val_t   = torch.tensor(y_val, dtype=torch.float32)
    X_test_t  = torch.tensor(X_test, dtype=torch.float32)
    y_test_t  = torch.tensor(y_test, dtype=torch.float32)

    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model = MLPClassifier(input_dim=input_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        avg_train_loss = total_loss / len(train_ds)

        # validation loss
        model.eval()
        with torch.no_grad():
            logits_val = model(X_val_t.to(device))
            val_loss = criterion(logits_val, y_val_t.to(device)).item()

        print(f"Epoch {epoch+1:02d} | train_loss={avg_train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()

    # load best
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved best MLP model to {MODEL_PATH}")

    # quick test AUC for sanity
    try:
        from sklearn.metrics import roc_auc_score
        model.eval()
        with torch.no_grad():
            logits_test = model(X_test_t.to(device))
            probs_test = torch.sigmoid(logits_test).cpu().numpy()
        auc = roc_auc_score(y_test, probs_test)
        print(f"Uncalibrated test AUC: {auc:.3f}")
    except Exception as e:
        print("Could not compute AUC:", e)

    return MODEL_PATH


def train_platt_calibrator():
    set_seed(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # reload splits to get val set in same way
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split_scaled()

    input_dim = X_train.shape[1]
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)

    model = MLPClassifier(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with torch.no_grad():
        logits_val = model(X_val_t)  # [N_val]

    calibrator = PlattCalibrator().to(device)
    optimizer = optim.Adam(calibrator.parameters(), lr=1e-2)
    criterion = nn.BCELoss()

    for epoch in range(200):
        calibrator.train()
        optimizer.zero_grad()
        probs_cal = calibrator(logits_val)
        loss = criterion(probs_cal, y_val_t)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 50 == 0:
            print(f"[Calibrator] Epoch {epoch+1:03d} | loss={loss.item():.4f}")

    torch.save(calibrator.state_dict(), CALIBRATOR_PATH)
    print(f"Saved Platt calibrator to {CALIBRATOR_PATH}")


def main():
    train_mlp()
    train_platt_calibrator()


if __name__ == "__main__":
    main()
