import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt

def select_points(image):
    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    fig,ax = plt.subplots(figsize = (8,8))
    ax.imshow(rgb)

    ax.set_title("klikaj zewnętrzne double 20 6 3 11")
    points = plt.ginput(4,timeout=0)

    plt.close(fig)

    if len(points) != 4:
        raise ValueError("zaznacz 4 punkty")
    return np.array(points, dtype =np.float32)

def normalize_board(image,source_points,size = 1000):
    center = size / 2
    r = size * 0.425

    dest_points = np.array([
        [center, center - r],
        [center + r, center],
        [center, center + r],
        [center - r, center]
    ],dtype= np.float32)

    m = cv2.getPerspectiveTransform(source_points,dest_points)
    correct = cv2.warpPerspective(image,m,(size,size))
    return correct, m


def main(image_path:str):
    image = cv2.imread(image_path)
    if image is None:
        return None

    points = select_points(image)

    correct, matrix = normalize_board(image,points)

    directory = Path(image_path).parent
    out = directory / "normalize.jpg"

    cv2.imwrite(str(out),correct)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(1)

    main(sys.argv[1])

