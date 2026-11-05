import os
import cv2
import numpy as np
import tensorflow as tf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "dart_unet_model.keras")

def main():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    
    img_path = os.path.join(SCRIPT_DIR, "raw_images", "6.jpg")
    bgr = cv2.imread(img_path)
    img_512 = cv2.resize(bgr, (512, 512))
    rgb = cv2.cvtColor(img_512, cv2.COLOR_BGR2RGB)
    inp = np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)
    
    pred = model.predict(inp, verbose=0)[0, :, :, 0]
    
    with open(os.path.join(SCRIPT_DIR, "debug_output.txt"), "w") as f:
        f.write(f"MIN: {float(pred.min())}\n")
        f.write(f"MAX: {float(pred.max())}\n")
        f.write(f"MEAN: {float(pred.mean())}\n")
        f.write(f"P95: {float(np.percentile(pred, 95))}\n")
        f.write(f"P99: {float(np.percentile(pred, 99))}\n")
        f.write(f"P99.9: {float(np.percentile(pred, 99.9))}\n")

if __name__ == "__main__":
    main()
