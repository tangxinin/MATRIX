"""Drug susceptibility classification using fixed parameters and YOLO crops."""
import argparse
import cv2
import pandas as pd
from cropping import extract_from_directory

BEST_W, BEST_TF, BEST_T1, BEST_T2 = 0.70, 181.00, 3.5, 8.0


def get_gray_and_l(crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray_mean = float(gray.mean())
    l_mean = float((rgb[:, :, 0].mean() + rgb[:, :, 1].mean() + rgb[:, :, 2].mean()) / 3.0)
    return gray_mean, l_mean


def predict_drug(sa, sb, sc):
    if sa >= BEST_TF:
        return "F"
    if sb >= BEST_TF or (sb - sa) >= BEST_T1:
        return "S"
    if sc >= BEST_TF or min(sc - sb, sc - sa) >= BEST_T2:
        return "I"
    return "R"


def run(image_dir, output_csv="result_triplets.csv",
        model_path="weights/best.pt", confidence=0.7):
    records = []
    for name, crops in extract_from_directory(image_dir, model_path, confidence):
        (ga, la), (gb, lb), (gc, lc) = [get_gray_and_l(crops[k]) for k in "abc"]
        sa = BEST_W * ga + (1 - BEST_W) * la
        sb = BEST_W * gb + (1 - BEST_W) * lb
        sc = BEST_W * gc + (1 - BEST_W) * lc
        pred = predict_drug(sa, sb, sc)
        records.append([name, pred])
    pd.DataFrame(records, columns=["Name", "Pred"]).to_csv(
        output_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {len(records)} triplets to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO crop + fixed-parameter Drug classification")
    parser.add_argument("--image-dir", required=True, help="Directory of full-chip images")
    parser.add_argument("--output-csv", default="result_triplets.csv")
    parser.add_argument("--model", default="weights/best.pt")
    parser.add_argument("--confidence", type=float, default=0.7)
    args = parser.parse_args()
    run(args.image_dir, args.output_csv, args.model, args.confidence)
