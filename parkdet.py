import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

WEIGHTS_DIR = os.path.join(BASE_DIR, "trained weights")
MODEL_PATH = os.path.join(WEIGHTS_DIR, "parkinson final stage classifier_95.h5")

IMAGES_DIR = os.path.join(BASE_DIR, "images")
TEST_IMAGES_DIR = os.path.join(IMAGES_DIR, "test images")

IMG_SIZE = (512, 512)  # (width, height)
CLASS_NAMES = ["Healthy (Control)", "Parkinsons (PD)"]  # index 0 = control, 1 = PD


def preprocess_image(filepath):
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        print(f"Warning: could not read image: {filepath}")
        return None, None

    # Resize
    img_bgr = cv2.resize(img_bgr, IMG_SIZE)

    # Color conversions like in your DataSet(enhance=True) pipeline
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_yuv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV)
    y, u, v = cv2.split(img_yuv)

    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(5, 5))
    y = clahe.apply(y)
    y = cv2.GaussianBlur(y, (3, 3), 1)

    img_yuv_clahe = cv2.merge((y, u, v))
    img_processed = cv2.cvtColor(img_yuv_clahe, cv2.COLOR_YUV2RGB)

    # Model expects 512x512x3 float32, values ~0–255 (no /255 during training)
    img_input = img_processed.astype("float32")
    img_input = np.expand_dims(img_input, axis=0)  # (1, 512, 512, 3)

    return img_input, img_processed


def run_diagnosis():
    # --- Sanity checks ---
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at\n  {MODEL_PATH}")
        return

    if not os.path.isdir(TEST_IMAGES_DIR):
        print(f"ERROR: Test image folder not found at\n  {TEST_IMAGES_DIR}")
        return

    print("Loading model...")
    try:
        model = load_model(MODEL_PATH, compile=False)
        print("Model loaded successfully.\n")
    except Exception as e:
        print("CRITICAL: Could not load model.")
        print(e)
        print("If you are on TF 2.16+, install `tf-keras` and keep TF_USE_LEGACY_KERAS=1.")
        return

    image_files = [
        f for f in os.listdir(TEST_IMAGES_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not image_files:
        print("No images found in 'images/test images'.")
        return

    plt.figure(figsize=(15, 10))
    count = 0

    for fname in sorted(image_files):
        if count >= 9:
            break

        path = os.path.join(TEST_IMAGES_DIR, fname)
        x, disp = preprocess_image(path)
        if x is None:
            continue

        # Forward pass — model has 2 outputs -> [score_control, score_pd]
        preds = model.predict(x, verbose=0)[0]  # shape (2,)
        pred_class = int(np.argmax(preds))      # same as old predict_classes
        total = float(preds[0] + preds[1]) or 1.0
        conf = float(preds[pred_class]) / total

        label = CLASS_NAMES[pred_class]
        is_pd = pred_class == 1
        color = "red" if is_pd else "green"

        print(f"Scan: {fname} -> {label} ({conf*100:.2f}%)")
        print(f"  Raw outputs: control={preds[0]:.4f}, pd={preds[1]:.4f}")

        # Plot
        plt.subplot(3, 3, count + 1)
        plt.imshow(disp)
        plt.title(f"{label}\nConf: {conf*100:.1f}%", color=color, fontsize=10)
        plt.axis("off")

        count += 1

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_diagnosis()
