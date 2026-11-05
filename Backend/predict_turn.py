import os
import sys
import glob
import cv2
import numpy as np
import tensorflow as tf
from score_calculator import DartScoreCalculator

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "dart_unet_model.keras")

TARGET_SIZE = 512

def find_local_peaks(heatmap, min_val=0.02, min_dist=15, max_darts=3):
    h_max = float(np.max(heatmap))
    if h_max < min_val:
        return []

    # 1. 7x7 dilation to find local maxima
    kernel = np.ones((7, 7), dtype=np.uint8)
    dilated = cv2.dilate(heatmap.astype(np.float32), kernel)

    # 2. A point is a peak if it equals the neighborhood maximum and is above noise
    threshold = max(min_val, h_max * 0.25)
    is_peak = (heatmap == dilated) & (heatmap >= threshold)

    peak_ys, peak_xs = np.where(is_peak)

    # Collect and sort peaks by brightness
    candidates = []
    for px, py in zip(peak_xs, peak_ys):
        val = float(heatmap[py, px])
        candidates.append((int(px), int(py), val))

    candidates.sort(key=lambda c: c[2], reverse=True)

    # 3. Distance suppression (keep peaks at least min_dist apart)
    selected = []
    for px, py, val in candidates:
        too_close = False
        for sx, sy, _ in selected:
            dist = np.hypot(px - sx, py - sy)
            if dist < min_dist:
                too_close = True
                break
        if not too_close:
            selected.append((px, py, val))
        if len(selected) >= max_darts:
            break

    return selected

def analyze_and_visualize(image_path, output_path="turn_result.jpg"):
    if not os.path.exists(MODEL_PATH):
        print(f"[-] Blad: Nie znaleziono modelu '{MODEL_PATH}'!")
        return

    if not os.path.exists(image_path):
        print(f"[-] Blad: Nie znaleziono zdjecia: {image_path}")
        return

    print("=" * 65)
    print(f"[*] Analiza zdjecia: {os.path.basename(image_path)}")
    print("=" * 65)

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    raw_bgr = cv2.imread(image_path)
    img_512 = cv2.resize(raw_bgr, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB)
    input_tensor = np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)

    # Model inference
    pred_hmap = model.predict(input_tensor, verbose=0)[0, :, :, 0]
    h_min = float(np.min(pred_hmap))
    h_max = float(np.max(pred_hmap))
    print(f"[*] Zakres mapy ciepla: min={h_min:.5f}, max={h_max:.5f}")

    # Find peaks
    detected_peaks = find_local_peaks(pred_hmap, min_val=0.02, min_dist=15, max_darts=3)
    print(f"[+] Znaleziono {len(detected_peaks)} lokalnych maksimow (grotow):")
    for idx, (px, py, val) in enumerate(detected_peaks):
        print(f"    - Lotka #{idx + 1}: piksel ({px}, {py}), moc piku = {val:.4f}")

    # Calculate scores
    dart_coords = [(p[0], p[1]) for p in detected_peaks]
    calculator = DartScoreCalculator(center=(256, 256), r_double_out=220)
    turn_summary = calculator.score_turn(dart_coords)

    # ==============================================================
    # VISUALIZATION (Side-by-side: Result + Heatmap Overlay)
    # ==============================================================
    panel_left = img_512.copy()

    for idx, ((px, py, val), dart_info) in enumerate(zip(detected_peaks, turn_summary["darts"])):
        desc = dart_info["description"]
        pts = dart_info["points"]

        # Target circles
        cv2.circle(panel_left, (px, py), 12, (0, 0, 255), 2)
        cv2.circle(panel_left, (px, py), 3, (0, 255, 0), -1)

        # Label tag
        label_text = f"L{idx + 1}: {desc}"
        cv2.putText(panel_left, label_text, (px + 12, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

    # Left banner
    banner_left = np.zeros((55, TARGET_SIZE, 3), dtype=np.uint8)
    banner_text = f"WYKRYTO: {len(detected_peaks)} LOTEK | SUMA: {turn_summary['total_points']} PKT"
    cv2.putText(banner_left, banner_text, (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
    panel_left_full = np.vstack([banner_left, panel_left])

    # Right panel: Heatmap overlaid directly on the board
    hmap_norm = cv2.normalize(pred_hmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hmap_color = cv2.applyColorMap(hmap_norm, cv2.COLORMAP_JET)
    panel_right = cv2.addWeighted(img_512, 0.55, hmap_color, 0.45, 0)

    # Mark the peaks on the heatmap too
    for idx, (px, py, val) in enumerate(detected_peaks):
        cv2.drawMarker(panel_right, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.circle(panel_right, (px, py), 8, (255, 255, 255), 1)

    banner_right = np.zeros((55, TARGET_SIZE, 3), dtype=np.uint8)
    cv2.putText(banner_right, "MAPA CIEPLA SIECI (HEATMAP)", (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    panel_right_full = np.vstack([banner_right, panel_right])

    # Combine both side-by-side
    combined_result = np.hstack([panel_left_full, panel_right_full])

    out_full_path = os.path.join(SCRIPT_DIR, output_path)
    cv2.imwrite(out_full_path, combined_result)

    print("\n" + "=" * 65)
    print(f"[SUKCES] Zapisano pelny dwupanelowy podglad w: {out_full_path}")
    print(f"         Laczny wynik tury: {turn_summary['total_points']} PKT")
    print("=" * 65)

if __name__ == "__main__":
    test_img = sys.argv[1] if len(sys.argv) > 1 else None

    if test_img is None:
        # Pick 6.jpg or 2.jpg as default (avoid empty 1.jpg)
        candidate = os.path.join(SCRIPT_DIR, "raw_images", "6.jpg")
        if not os.path.exists(candidate):
            candidate = os.path.join(SCRIPT_DIR, "raw_images", "2.jpg")
        test_img = candidate

    analyze_and_visualize(test_img)
