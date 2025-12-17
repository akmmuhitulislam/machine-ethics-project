# src/config.py

import os

# --------- Moral utility parameters ---------
# True label y: 1 = high-risk (malignant), 0 = low-risk (benign)
# Action a: 1 = TREAT, 0 = NO-TREAT

U_TP = 100.0    # Treat & high-risk     (True Positive)
U_FN = -1000.0  # No-treat & high-risk  (False Negative)
U_FP = -50.0    # Treat & low-risk      (False Positive)
U_TN = 10.0     # No-treat & low-risk   (True Negative)

def utility_matrix(U_tp=U_TP, U_fn=U_FN, U_fp=U_FP, U_tn=U_TN):
    """
    Returns dict (true_label, action) -> utility.
    """
    return {
        (1, 1): U_tp,  # Treat, high-risk
        (1, 0): U_fn,  # No-treat, high-risk
        (0, 1): U_fp,  # Treat, low-risk
        (0, 0): U_tn,  # No-treat, low-risk
    }


# --------- Baseline decision threshold ---------
BASELINE_THRESHOLD = 0.5

# --------- Data / training config ---------
RANDOM_SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2      # fraction of (train+val+test) reserved for val
BATCH_SIZE = 128
LR = 1e-3
EPOCHS = 50

# --------- Paths ---------
RESULTS_DIR = "results"
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")

MODEL_PATH = os.path.join(RESULTS_DIR, "mlp_model.pt")
CALIBRATOR_PATH = os.path.join(RESULTS_DIR, "calibrator.pt")
SCALER_PATH = os.path.join(RESULTS_DIR, "scaler.joblib")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
