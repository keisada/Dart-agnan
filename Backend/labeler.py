import os
import json
import glob
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_IMAGES_DIR = os.path.join(SCRIPT_DIR, "raw_images")
OUTPUT_LABELS_FILE = os.path.join(SCRIPT_DIR, "raw_labels.json")

TARGET_SIZE = 512       # Standard model resolution (512x512)
DISPLAY_SIZE = 768      # Comfortable window size on desktop (768x768)
SCALE = DISPLAY_SIZE / float(TARGET_SIZE)

current_points_512 = []
img_512 = None
img_display = None

def mouse_callback(event, x, y, flags, param):
    global current_points_512
    if event == cv2.EVENT_LBUTTONDOWN:
        pt_x = int(round(x / SCALE))
        pt_y = int(round(y / SCALE))
        pt_x = max(0, min(TARGET_SIZE - 1, pt_x))
        pt_y = max(0, min(TARGET_SIZE - 1, pt_y))
        
        current_points_512.append({"x": pt_x, "y": pt_y})
        redraw()

def redraw():
    global img_512, img_display, current_points_512
    img_display = cv2.resize(img_512, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_LINEAR)

    overlay = img_display.copy()
    cv2.rectangle(overlay, (0, 0), (DISPLAY_SIZE, 42), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, img_display, 0.35, 0, img_display)

    info_str = f"Groty: {len(current_points_512)} | [LPM] Dodaj | [U] Cofnij | [R] Reset | [SPACJA] Zapisz i dalej"
    cv2.putText(img_display, info_str, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    for idx, pt in enumerate(current_points_512):
        disp_x = int(round(pt["x"] * SCALE))
        disp_y = int(round(pt["y"] * SCALE))

        cv2.circle(img_display, (disp_x, disp_y), 9, (0, 0, 255), 2)
        cv2.circle(img_display, (disp_x, disp_y), 2, (0, 255, 0), -1)
        cv2.drawMarker(img_display, (disp_x, disp_y), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)

        coord_label = f"#{idx + 1} ({pt['x']},{pt['y']})"
        cv2.putText(
            img_display,
            coord_label,
            (disp_x + 12, disp_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

    cv2.imshow("Dart-Agnan Labeler (512x512)", img_display)

def main():
    global img_512, current_points_512

    supported_extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    image_paths = []
    for ext in supported_extensions:
        image_paths.extend(glob.glob(os.path.join(RAW_IMAGES_DIR, ext)))

    image_paths = sorted(list(set(image_paths)))

    if not image_paths:
        print(f"[-] Brak zdjec w folderze '{RAW_IMAGES_DIR}'!")
        return

    labels = {}
    if os.path.exists(OUTPUT_LABELS_FILE):
        try:
            with open(OUTPUT_LABELS_FILE, "r", encoding="utf-8") as f:
                labels = json.load(f)
            print(f"[+] Wczytano istniejace etykiety dla {len(labels)} zdjec z {OUTPUT_LABELS_FILE}.")
        except Exception as e:
            print(f"[!] Nie udalo sie wczytac {OUTPUT_LABELS_FILE}: {e}")

    window_name = "Dart-Agnan Labeler (512x512)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, mouse_callback)

    total_imgs = len(image_paths)
    print("=" * 65)
    print("       DART-AGNAN - ETYKIETOWANIE W ROZDZIELCZOSCI 512x512")
    print("=" * 65)
    print(f" Folder zdjec: {RAW_IMAGES_DIR}")
    print(f" Plik etykiet: {OUTPUT_LABELS_FILE}")
    print("=" * 65)

    for idx, path in enumerate(image_paths):
        filename = os.path.basename(path)
        raw_bgr = cv2.imread(path)

        if raw_bgr is None:
            continue

        img_512 = cv2.resize(raw_bgr, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)

        if filename in labels:
            current_points_512 = list(labels[filename].get("points", []))
            print(f"[{idx + 1}/{total_imgs}] {filename} (wczytano {len(current_points_512)} punktow)")
        else:
            current_points_512 = []
            print(f"[{idx + 1}/{total_imgs}] {filename}")

        cv2.setWindowTitle(window_name, f"[{idx + 1}/{total_imgs}] {filename} - {len(current_points_512)} grotow")
        redraw()

        while True:
            key = cv2.waitKey(20) & 0xFF

            if key == 32 or key == 13:
                labels[filename] = {
                    "width": TARGET_SIZE,
                    "height": TARGET_SIZE,
                    "points": list(current_points_512)
                }
                print(f"    -> Zapisano {len(current_points_512)} punkt(y/ow) dla {filename}")
                break

            elif key == ord('u') or key == ord('U'):
                if current_points_512:
                    removed = current_points_512.pop()
                    print(f"    [Cofnieto] punkt ({removed['x']}, {removed['y']})")
                    redraw()

            elif key == ord('r') or key == ord('R'):
                current_points_512 = []
                print("    [Reset] wyczyszczono punkty.")
                redraw()

            elif key == ord('q') or key == ord('Q') or key == 27:
                labels[filename] = {
                    "width": TARGET_SIZE,
                    "height": TARGET_SIZE,
                    "points": list(current_points_512)
                }
                with open(OUTPUT_LABELS_FILE, "w", encoding="utf-8") as f:
                    json.dump(labels, f, indent=2)
                print(f"\n[+] Zapisano postep do {OUTPUT_LABELS_FILE}. Koniec.")
                cv2.destroyAllWindows()
                return

    with open(OUTPUT_LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    cv2.destroyAllWindows()
    print("\n" + "=" * 65)
    print(f"[SUKCES] Oznaczono wszystkie {len(labels)} zdjec!")
    print(f"         Wspolrzedne w formacie 512x512 zapisano w: {OUTPUT_LABELS_FILE}")
    print("=" * 65)

if __name__ == "__main__":
    main()
