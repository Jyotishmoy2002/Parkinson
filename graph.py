import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# --- 1. CONFIG ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

WEIGHTS_DIR = os.path.join(BASE_DIR, "trained weights")
MODEL_PATH = os.path.join(WEIGHTS_DIR, "parkinson final stage classifier_95.h5")

IMAGES_DIR = os.path.join(BASE_DIR, "images")
TEST_IMAGES_DIR = os.path.join(IMAGES_DIR, "test images")

IMG_SIZE = (512, 512)
CLASS_NAMES = ["Healthy (Control)", "Parkinsons (PD)"]  # 0 = control, 1 = PD


def preprocess_image(filepath):
    """
    Same preprocessing as training (CLAHE + Gaussian blur on Y in YUV space).
    """
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        print(f"Warning: could not read image: {filepath}")
        return None

    img_bgr = cv2.resize(img_bgr, IMG_SIZE)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_yuv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV)
    y, u, v = cv2.split(img_yuv)

    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(5, 5))
    y = clahe.apply(y)
    y = cv2.GaussianBlur(y, (3, 3), 1)

    img_yuv_clahe = cv2.merge((y, u, v))
    img_processed = cv2.cvtColor(img_yuv_clahe, cv2.COLOR_YUV2RGB)

    x = img_processed.astype("float32")
    x = np.expand_dims(x, axis=0)
    return x


def infer_true_label_from_name(filename: str):
    """
    Uses the filename to get the ground truth:
    - contains 'control' -> 0
    - contains 'pd'      -> 1
    Else: return None (skip)
    """
    name = filename.lower()
    if "control" in name:
        return 0
    if "pd" in name:
        return 1
    return None


def main():
    # --- 2. LOAD MODEL ---
    print(f"Looking for model at:\n  {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("ERROR: model file not found.")
        return

    try:
        model = load_model(MODEL_PATH, compile=False)
        print("Model loaded. Evaluating on test images...\n")
    except Exception as e:
        print("CRITICAL: Could not load model.")
        print(e)
        print("If you are on TF 2.16+, install `tf-keras` and keep TF_USE_LEGACY_KERAS=1.")
        return

    # --- 3. COLLECT DATA ---
    if not os.path.isdir(TEST_IMAGES_DIR):
        print(f"ERROR: Test image folder not found at\n  {TEST_IMAGES_DIR}")
        return

    files = [
        f for f in os.listdir(TEST_IMAGES_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not files:
        print("No images found in 'images/test images'.")
        return

    y_true = []
    y_pred = []
    y_scores = []  # score for PD class (index 1)

    for fname in sorted(files):
        label = infer_true_label_from_name(fname)
        if label is None:
            print(f"Skipping {fname} (cannot infer label from name).")
            continue

        path = os.path.join(TEST_IMAGES_DIR, fname)
        x = preprocess_image(path)
        if x is None:
            continue

        outputs = model.predict(x, verbose=0)[0]  # shape (2,)
        pred_class = int(np.argmax(outputs))
        score_pd = float(outputs[1])  # PD neuron output

        y_true.append(label)
        y_pred.append(pred_class)
        y_scores.append(score_pd)

        print(
            f"{fname:40s} | "
            f"true={CLASS_NAMES[label]:16s} | "
            f"pred={CLASS_NAMES[pred_class]} | "
            f"raw=[{outputs[0]:.4f}, {outputs[1]:.4f}]"
        )

    if not y_true:
        print("No labelled images processed (filenames missing 'control' / 'pd').")
        return

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    # --- 4. CONFUSION MATRIX ---
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: Healthy", "Pred: PD"],
        yticklabels=["Actual: Healthy", "Actual: PD"],
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.show()

    # --- 5. ROC CURVE ---
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], lw=1, linestyle="--", color="gray")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (PD as positive class)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- 6. TEXT METRICS ---
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    print("Note: Confusion matrix & report computed with scikit-learn.\n")


if __name__ == "__main__":
    main()
