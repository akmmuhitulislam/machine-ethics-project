# src/sensitivity_analysis.py

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from .data_utils import load_scaled_for_inference
from .model import MLPClassifier, PlattCalibrator
from .config import (
    MODEL_PATH, CALIBRATOR_PATH, PLOTS_DIR,
)
from .evaluate_policies import evaluate_policy, utilitarian_decision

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
        probs_cal = calibrator(logits_test).cpu().numpy()

    y_true = y_test

    U_FN_values = [-200, -500, -1000, -2000, -5000]
    avg_utils = []
    fn_rates = []
    fp_rates = []

    for U_FN in U_FN_values:
        U_TP = 100.0
        U_FP = -500.0
        U_TN = 10.0

        U = {
            (1, 1): U_TP,
            (1, 0): U_FN,
            (0, 1): U_FP,
            (0, 0): U_TN,
        }

        actions = np.array([
            utilitarian_decision(float(p), U) for p in probs_cal
        ])

        stats = evaluate_policy(actions, y_true, U)
        avg_utils.append(stats["avg_utility"])

        # compute FN and FP rates
        y_arr = np.array(y_true)
        fn = np.logical_and(y_arr == 1, actions == 0).sum()
        fp = np.logical_and(y_arr == 0, actions == 1).sum()
        pos = (y_arr == 1).sum()
        neg = (y_arr == 0).sum()
        fn_rate = fn / pos if pos > 0 else 0.0
        fp_rate = fp / neg if neg > 0 else 0.0

        fn_rates.append(fn_rate)
        fp_rates.append(fp_rate)

        print(f"U_FN={U_FN:7.1f} | avg_utility={stats['avg_utility']:.3f} | FN_rate={fn_rate:.3f}, FP_rate={fp_rate:.3f}")

    # Plot average utility vs U_FN
    plt.figure()
    plt.plot(np.abs(U_FN_values), avg_utils, marker="o")
    plt.xlabel("U_FN (penalty for false negative)")
    plt.ylabel("Average utility")
    plt.title("Average utility vs false-negative penalty")
    plt.grid(True)
    plt.savefig(os.path.join(PLOTS_DIR, "avg_utility_vs_UFN.png"), dpi=200)
    plt.close()

    # Plot FN and FP rates vs U_FN
    plt.figure()
    plt.plot(np.abs(U_FN_values), fn_rates, marker="o", label="FN rate")
    plt.plot(np.abs(U_FN_values), fp_rates, marker="s", label="FP rate")
    plt.xlabel("U_FN (penalty for false negative)")
    plt.ylabel("Rate")
    plt.title("FN/FP rates vs false-negative penalty")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(PLOTS_DIR, "fn_fp_rates_vs_UFN.png"), dpi=200)
    plt.close()

    print(f"Saved sensitivity plots in {PLOTS_DIR}")

if __name__ == "__main__":
    main()
