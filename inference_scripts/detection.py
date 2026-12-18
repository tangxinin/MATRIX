"""YOLO chamber detection and geometric grouping for zy-chip."""
from pathlib import Path
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

def standardize_image(image, target_size=1280):
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), 200, dtype=np.uint8)
    y, x = (target_size-new_h)//2, (target_size-new_w)//2
    canvas[y:y+new_h, x:x+new_w] = resized
    return canvas

def detect_chip_circle(image):
    h, w = image.shape[:2]
    max_dim = max(h, w)
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
        param1=100, param2=30, minRadius=int(max_dim*2/5), maxRadius=int(max_dim/2))
    if circles is None:
        return None, None
    cx, cy, radius = np.uint16(np.around(circles[0, 0]))
    return (int(cx), int(cy)), int(radius)

def detect_chambers(image, model, confidence=0.7, distance_tolerance=50):
    center, radius = detect_chip_circle(image)
    if center is None:
        raise ValueError("Chip circle could not be detected.")
    cx, cy = center
    target_radii = {"a": radius*0.5, "b": radius*0.75, "c": radius*0.9}
    detected = []
    for result in model(image, conf=confidence):
        if result.boxes is None:
            continue
        for box in result.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box[:4])
            bx, by = (x1+x2)/2, (y1+y2)/2
            distance = float(np.hypot(bx-cx, by-cy))
            angle = float(np.degrees(np.arctan2(by-cy, bx-cx)) % 360)
            label = next((k for k, r in target_radii.items()
                          if abs(distance-r) <= distance_tolerance), None)
            if label:
                detected.append((distance, angle, label, (x1,y1,x2,y2)))
    detected.sort(key=lambda item: item[1])
    # The original workflow groups nearby angular detections and infers missing ring labels.
    groups, current = [], []
    for chamber in detected:
        if not current or abs(chamber[1]-np.mean([x[1] for x in current])) <= 5:
            current.append(chamber)
        else:
            groups.append(current); current = [chamber]
    if current: groups.append(current)
    avg_dist = {k: np.mean([x[0] for x in detected if x[2] == k])
                if any(x[2] == k for x in detected) else np.nan for k in "abc"}
    for group in groups:
        labels = {x[2] for x in group}
        if len(group) >= 3 or len(group) == 0:
            continue
        boxes = [x[3] for x in group]
        angles = [x[1] for x in group]
        missing = [k for k in "abc" if k not in labels]
        for label in missing:
            if len(group) == 1:
                angle, box = angles[0], boxes[0]
                width, height = box[2]-box[0], box[3]-box[1]
            else:
                angle = float(np.mean(angles))
                width = float(np.mean([b[2]-b[0] for b in boxes]))
                height = float(np.mean([b[3]-b[1] for b in boxes]))
            distance = avg_dist[label]
            if np.isnan(distance):
                continue
            bx = int(cx + distance*np.cos(np.radians(angle)))
            by = int(cy + distance*np.sin(np.radians(angle)))
            inferred = (int(bx-width/2), int(by-height/2), int(bx+width/2), int(by+height/2))
            detected.append((float(distance), angle, label, inferred))
    if len(detected) < 45:
        raise ValueError(f"Insufficient chamber detections ({len(detected)}; expected >=45).")
    detected.sort(key=lambda item: item[1])
    angles = [x[1] for x in detected]
    gaps = [angles[i+1]-angles[i] for i in range(len(angles)-1)]
    gaps.append(angles[0]+360-angles[-1])
    threshold = np.mean(gaps)+np.std(gaps)
    gap_index = next((i for i, gap in enumerate(gaps) if gap > threshold), 0)
    start = (gap_index+1) % len(detected)
    rotated = detected[start:]+detected[:start]
    rotated.reverse()
    groups = []
    for i in range(0, len(rotated), 3):
        group = rotated[i:i+3]
        if len(group) == 3:
            group.sort(key=lambda item: item[0])
            groups.append(group)
    return image, center, radius, groups

def run_detection(image_dir, output_dir, model_path="weights/best.pt", confidence=0.7):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_path)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for path in sorted(Path(image_dir).iterdir()):
        if path.suffix.lower() not in exts: continue
        image = cv2.imread(str(path))
        if image is None: continue
        image = standardize_image(image)
        try:
            _, _, _, groups = detect_chambers(image, model, confidence)
        except ValueError as exc:
            print(f"[SKIP] {path.name}: {exc}"); continue
        for i, group in enumerate(groups, 1):
            x1, y1, _, _ = group[2][3]
            cv2.putText(image, f"{i}", (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (255, 0, 0), 2)
        cv2.imwrite(str(output_dir/f"{path.stem}_detected.png"), image)
        print(f"Detected {len(groups)*3} chambers: {path.name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect and geometrically arrange chip chambers.")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-dir", default="output/detection")
    parser.add_argument("--model", default="weights/best.pt")
    parser.add_argument("--confidence", type=float, default=0.7)
    args = parser.parse_args()
    run_detection(args.image_dir, args.output_dir, args.model, args.confidence)
