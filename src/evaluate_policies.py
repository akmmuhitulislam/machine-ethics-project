# src/evaluate_policies.py

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, accuracy_score

from .data_utils import load_scaled_for_inference
from .model import MLPClassifier, PlattCalibrator
from .config import (
    MODEL_PATH, CALIBRATOR_PATH,
    utility_matrix, BASELINE_THRESHOLD,
)

def utilitarian_decision(p, U):
    """
    p: calibrated P(y=1 | x)
    U: dict (true_label, action) -> utility

    EU(treat)    = p * U_TP + (1-p) * U_FP
    EU(no-treat) = p * U_FN + (1-p) * U_TN
    """
    U_TP = U[(1, 1)]
    U_FN = U[(1, 0)]
    U_FP = U[(0, 1)]
    U_TN = U[(0, 0)]

    EU_treat = p * U_TP + (1.0 - p) * U_FP
    EU_not   = p * U_FN + (1.0 - p) * U_TN

    return 1 if EU_treat >= EU_not else 0

def evaluate_policy(actions, y_true, U):
    """
    actions, y_true: 0/1 arrays
    U: utility dict
    """
    total_utility = 0.0
    utils_per_case = []
    for yi, ai in zip(y_true, actions):
        u = U[(int(yi), int(ai))]
        total_utility += u
        utils_per_case.append(u)

    acc = accuracy_score(y_true, actions)
    cm = confusion_matrix(y_true, actions, labels=[1, 0])

    return {
        "accuracy": acc,
        "total_utility": total_utility,
        "avg_utility": total_utility / len(y_true),
        "cm": cm,
        "utilities": np.array(utils_per_case),
    }

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X_dev, y_dev, X_test, y_test = load_scaled_for_inference()
    input_dim = X_dev.shape[1]

    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)

    model = MLPClassifier(input_dim=input_dim).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    calibrator = PlattCalibrator().to(device)
    calibrator.load_state_dict(torch.load(CALIBRATOR_PATH, map_location=device))
    calibrator.eval()

    with torch.no_grad():
        logits_test = model(X_test_t)
        probs_uncal = torch.sigmoid(logits_test).cpu().numpy()
        probs_cal = calibrator(logits_test).cpu().numpy()

    y_true = y_test

    U = utility_matrix()

    # Baseline policy: threshold on calibrated probabilities
    baseline_actions = (probs_cal >= BASELINE_THRESHOLD).astype(int)
    baseline_stats = evaluate_policy(baseline_actions, y_true, U)

    print("=== Baseline policy (threshold) ===")
    print(f"Accuracy      : {baseline_stats['accuracy']:.3f}")
    print(f"Total utility : {baseline_stats['total_utility']:.1f}")
    print(f"Avg utility   : {baseline_stats['avg_utility']:.3f}")
    print(f"Confusion matrix (rows=y, cols=action [1,0]):\n{baseline_stats['cm']}")

    # Utilitarian policy
    util_actions = []
    for p in probs_cal:
        a = utilitarian_decision(float(p), U)
        util_actions.append(a)
    util_actions = np.array(util_actions)

    util_stats = evaluate_policy(util_actions, y_true, U)
    print("\n=== Utilitarian policy (expected utility) ===")
    print(f"Accuracy      : {util_stats['accuracy']:.3f}")
    print(f"Total utility : {util_stats['total_utility']:.1f}")
    print(f"Avg utility   : {util_stats['avg_utility']:.3f}")
    print(f"Confusion matrix (rows=y, cols=action [1,0]):\n{util_stats['cm']}")

if __name__ == "__main__":
    main()
