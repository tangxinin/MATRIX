"""CNN binary classification for zy-chip images; exports predictions to CSV."""
from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def load_images(image_dir, size=(224, 224)):
    paths = sorted(p for p in Path(image_dir).iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    images, names = [], []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"[WARN] Cannot read image: {path}")
            continue
        images.append(cv2.resize(image, size))
        names.append(path.name)
    if not images:
        raise RuntimeError(f"No readable images found in {image_dir}")
    return np.asarray(images, dtype=np.float32) / 255.0, names

def classify(image_dir, output_csv, model_path="weights/zy_model_xcepf0001.keras",
             threshold=0.5, batch_size=32):
    model = load_model(model_path)
    images, names = load_images(image_dir)
    scores = np.asarray(model.predict(images, batch_size=batch_size, verbose=1)).reshape(-1)
    predictions = (scores > threshold).astype(int)
    df = pd.DataFrame({"File Name": names, "Classify Result": scores,
                       "Prediction": predictions})
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"CSV saved: {output_csv}")
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict image classes with the zy-chip CNN.")
    parser.add_argument("--image-dir", required=True, help="Directory containing input images")
    parser.add_argument("--output-csv", default="output/prediction_results.csv")
    parser.add_argument("--model", default="weights/zy_model_xcepf0001.keras")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    classify(args.image_dir, args.output_csv, args.model, args.threshold, args.batch_size)
