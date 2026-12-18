"""Thiol assay classification using fixed thresholds and YOLO crops."""
import argparse
from pathlib import Path
import cv2
import pandas as pd
from cropping import extract_from_directory

BEST_C1, BEST_C2, BEST_C3 = 6.80, 3.20, 5.40


def get_red_blue_means(crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return float(rgb[:, :, 0].mean()), float(rgb[:, :, 2].mean())


def decode_thiol(sa, sb, sc):
    bits = f"{int(sa > BEST_C1)}{int(sb > BEST_C2)}{int(sc > BEST_C3)}"
    return {"111": "NC", "000": "CA", "001": "GSH", "110": "Cys", "010": "Hcy"}.get(bits, "UNKNOWN")


def run(image_dir, output_csv="result_triplets.csv",
        model_path="weights/best.pt", confidence=0.7):
    records = []
    for name, crops in extract_from_directory(image_dir, model_path, confidence):
        (ra, ba), (rb, bb), (rc, bc) = [get_red_blue_means(crops[k]) for k in "abc"]
        sa, sb, sc = ba - ra, bb - rb, bc - rc
        pred = decode_thiol(sa, sb, sc)
        records.append([name, pred])
    pd.DataFrame(records, columns=["Name", "Pred"]).to_csv(
        output_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {len(records)} triplets to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO crop + fixed-threshold Thiol classification")
    parser.add_argument("--image-dir", required=True, help="Directory of full-chip images")
    parser.add_argument("--output-csv", default="result_triplets.csv")
    parser.add_argument("--model", default="weights/best.pt")
    parser.add_argument("--confidence", type=float, default=0.7)
    args = parser.parse_args()
    run(args.image_dir, args.output_csv, args.model, args.confidence)
