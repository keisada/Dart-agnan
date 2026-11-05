import os
import json
import glob
import random
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_IMAGES_DIR = os.path.join(SCRIPT_DIR, "raw_images")
LABELS_FILE = os.path.join(SCRIPT_DIR, "raw_labels.json")
DATASET_DIR = os.path.join(SCRIPT_DIR, "dataset")

TARGET_SIZE = 512              # 512x512
GAUSSIAN_SIGMA = 5.0           # Radius of the peak
SAMPLES_PER_IMAGE = 30         # 30 variations per raw image
VAL_SPLIT = 0.2                # 20% val, 80% train

def create_gaussian_heatmap(size, points, sigma=5.0):
    """
    Creates a single-channel 2D Gaussian heatmap [0.0, 1.0] for the given points.
    """
    h, w = size
    heatmap = np.zeros((h, w), dtype=np.float32)

    if not points:
        return heatmap

    y_grid, x_grid = np.ogrid[0:h, 0:w]
    two_sigma_sq = 2.0 * (sigma ** 2)

    for pt in points:
        px, py = pt["x"], pt["y"]
        if 0 <= px < w and 0 <= py < h:
            dist_sq = (x_grid - px) ** 2 + (y_grid - py) ** 2
            blob = np.exp(-dist_sq / two_sigma_sq)
            heatmap = np.maximum(heatmap, blob)

    return heatmap

def rotate_points_opencv(points, rot_matrix):
    """
    Transforms points using the EXACT same affine matrix (rot_matrix)
    that OpenCV uses to rotate the image. Guaranteed 100% pixel-perfect match.
    """
    if not points:
        return []

    # OpenCV transform expects shape (1, N, 2)
    pts_array = np.array([[[pt["x"], pt["y"]] for pt in points]], dtype=np.float32)
    transformed_pts = cv2.transform(pts_array, rot_matrix)[0]

    valid_points = []
    for pt in transformed_pts:
        rx, ry = float(pt[0]), float(pt[1])
        if 0 <= rx < TARGET_SIZE and 0 <= ry < TARGET_SIZE:
            valid_points.append({"x": round(rx, 1), "y": round(ry, 1)})

    return valid_points

def augment_image_and_points(img_512, base_points, angle_deg):
    """
    Rotates image and points by angle_deg around center (256, 256)
    using OpenCV's unified affine transformation.
    """
    cx, cy = TARGET_SIZE / 2.0, TARGET_SIZE / 2.0
    rot_matrix = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

    # Rotate image
    rotated_img = cv2.warpAffine(
        img_512,
        rot_matrix,
        (TARGET_SIZE, TARGET_SIZE),
        borderMode=cv2.BORDER_REFLECT_101
    )

    # Rotate points with identical OpenCV matrix
    rotated_points = rotate_points_opencv(base_points, rot_matrix)

    # Photometric augmentation (brightness and contrast)
    alpha = random.uniform(0.85, 1.15)
    beta = random.uniform(-15, 15)
    aug_img = np.clip(alpha * rotated_img + beta, 0, 255).astype(np.uint8)

    # Slight blur occasionally
    if random.random() < 0.2:
        aug_img = cv2.GaussianBlur(aug_img, (3, 3), 0)

    return aug_img, rotated_points

def main():
    print(f"[*] Szukam etykiet w: {LABELS_FILE}")
    if not os.path.exists(LABELS_FILE):
        print(f"[-] Blad: Nie znaleziono pliku '{LABELS_FILE}'!")
        return

    with open(LABELS_FILE, "r", encoding="utf-8") as f:
        labels_data = json.load(f)

    if not labels_data:
        print(f"[-] Plik '{LABELS_FILE}' jest pusty!")
        return

    for split in ["train", "val"]:
        os.makedirs(os.path.join(DATASET_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, split, "heatmaps"), exist_ok=True)

    print("=" * 65)
    print("      DART-AGNAN - GENERATOR ZBIORU DANYCH (512x512)")
    print("=" * 65)
    print(f" Wczytano bazowych zdjec:    {len(labels_data)}")
    print(f" Liczba probek z 1 zdjecia: {SAMPLES_PER_IMAGE}")
    print(f" Rotacja:                   OpenCV Unified Affine Matrix")
    print(f" Zapis do folderu:          {DATASET_DIR}")
    print("=" * 65)

    raw_items = list(labels_data.items())
    random.shuffle(raw_items)

    val_count = max(1, int(len(raw_items) * VAL_SPLIT))
    train_items = raw_items[val_count:]
    val_items = raw_items[:val_count]

    splits = [("train", train_items), ("val", val_items)]
    total_generated = 0
    preview_saved = False

    for split_name, items in splits:
        sample_idx = 0
        split_metadata = {}

        for filename, data in items:
            img_path = os.path.join(RAW_IMAGES_DIR, filename)
            raw_img = cv2.imread(img_path)

            if raw_img is None:
                continue

            # Ensure 512x512
            img_512 = cv2.resize(raw_img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
            base_points = data.get("points", [])

            for i in range(SAMPLES_PER_IMAGE):
                sample_idx += 1
                total_generated += 1

                # Angle: 0 for the first sample, random angle [1, 359] for others
                angle = 0.0 if i == 0 else random.uniform(5.0, 355.0)

                aug_img, aug_pts = augment_image_and_points(img_512, base_points, angle)

                # Generate Heatmap for rotated points
                heatmap = create_gaussian_heatmap((TARGET_SIZE, TARGET_SIZE), aug_pts, sigma=GAUSSIAN_SIGMA)
                heatmap_uint8 = (heatmap * 255.0).astype(np.uint8)

                out_name = f"{split_name}_{sample_idx:05d}.jpg"
                out_img_path = os.path.join(DATASET_DIR, split_name, "images", out_name)
                out_hmap_path = os.path.join(DATASET_DIR, split_name, "heatmaps", f"{split_name}_{sample_idx:05d}.png")

                cv2.imwrite(out_img_path, aug_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(out_hmap_path, heatmap_uint8)

                split_metadata[out_name] = {
                    "source": filename,
                    "rotation_deg": round(angle, 1),
                    "points": aug_pts,
                    "num_darts": len(aug_pts)
                }

                # Save preview specifically for an OBRÓCONE (ROTATED) sample with darts
                if not preview_saved and i > 0 and len(aug_pts) >= 2:
                    hmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
                    blended = cv2.addWeighted(aug_img, 0.65, hmap_color, 0.35, 0)
                    for pt in aug_pts:
                        cv2.circle(blended, (int(pt["x"]), int(pt["y"])), 3, (255, 255, 255), -1)
                        cv2.circle(blended, (int(pt["x"]), int(pt["y"])), 8, (0, 0, 255), 1)
                    preview_path = os.path.join(DATASET_DIR, "preview_heatmap_check.jpg")
                    cv2.imwrite(preview_path, blended)
                    preview_saved = True

        meta_path = os.path.join(DATASET_DIR, split_name, "annotations.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(split_metadata, f, indent=2)

        print(f"[+] Zapisano split '{split_name}': {sample_idx} probek.")

    print("\n" + "=" * 65)
    print(f"[SUKCES] Wygenerowano lacznie {total_generated} probek!")
    print(f"         Lokalizacja: {DATASET_DIR}")
    if preview_saved:
        print(f"         Podglad obroconej tarczy z nalozona mapa: {os.path.join(DATASET_DIR, 'preview_heatmap_check.jpg')}")
    print("=" * 65)

if __name__ == "__main__":
    main()
