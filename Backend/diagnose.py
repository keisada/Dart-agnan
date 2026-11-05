import os
import glob
import cv2
import numpy as np
import tensorflow as tf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "dart_unet_model.keras")
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[-] Brak modelu: {MODEL_PATH}")
        return

    print("[*] Wczytywanie modelu...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    val_images = sorted(glob.glob(os.path.join(DATASET_DIR, "val", "images", "*.jpg")))
    val_hmaps = sorted(glob.glob(os.path.join(DATASET_DIR, "val", "heatmaps", "*.png")))

    if not val_images:
        print("[-] Brak zdjec walidacyjnych!")
        return

    print(f"[*] Sprawdzam pierwsze 3 probki walidacyjne:\n")

    for i in range(min(3, len(val_images))):
        img_p = val_images[i]
        hmap_p = val_hmaps[i]

        bgr = cv2.imread(img_p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)

        # Ground truth
        gt_hmap = cv2.imread(hmap_p, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        # Prediction
        pred = model.predict(inp, verbose=0)[0, :, :, 0]

        print(f"Probka #{i + 1}: {os.path.basename(img_p)}")
        print(f"  Ground Truth max: {gt_hmap.max():.4f}, liczba pikseli > 0.5: {(gt_hmap > 0.5).sum()}")
        print(f"  Model Pred   min: {pred.min():.5f}, max: {pred.max():.5f}, mean: {pred.mean():.5f}")
        print(f"  Model Pred percentyle: 90%: {np.percentile(pred, 90):.5f}, 99%: {np.percentile(pred, 99):.5f}, 99.9%: {np.percentile(pred, 99.9):.5f}")
        
        # Save visualization: normalized prediction
        pred_norm = cv2.normalize(pred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        pred_color = cv2.applyColorMap(pred_norm, cv2.COLORMAP_JET)
        
        vis = np.hstack([
            bgr,
            cv2.applyColorMap((gt_hmap * 255).astype(np.uint8), cv2.COLORMAP_JET),
            pred_color
        ])
        cv2.imwrite(os.path.join(SCRIPT_DIR, f"diagnose_sample_{i + 1}.jpg"), vis)
        print(f"  -> Zapisano porownanie: diagnose_sample_{i + 1}.jpg\n")

if __name__ == "__main__":
    main()
