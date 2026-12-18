"""YOLO detection and in-memory triplet chamber cropping (no image/CSV export)."""
from pathlib import Path
import cv2
from ultralytics import YOLO
from detection import standardize_image, detect_chambers

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def crop_box(image, box):
    """Return a chamber crop from a standardized BGR image, or None if invalid."""
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(image.shape[1], int(x2)), min(image.shape[0], int(y2))
    crop = image[y1:y2, x1:x2]
    return crop if crop.size else None


def get_triplet_crops(image, model, confidence=0.7):
    """Detect/group chambers in one full-chip image and return {group_id: {a,b,c: crop}}.

    Crops remain in memory; no cropped images, marked images, or statistics files
    are written. group_id is '<image-stem>_G<group-number>'.
    """
    standardized = standardize_image(image)
    _, _, _, groups = detect_chambers(standardized, model, confidence)
    triplets = {}
    for group_idx, group in enumerate(groups, start=1):
        chamber_crops = {}
        for _, _, label, box in group:
            crop = crop_box(standardized, box)
            if crop is not None:
                chamber_crops[label] = crop
        if all(k in chamber_crops for k in ("a", "b", "c")):
            triplets[group_idx] = chamber_crops
    return triplets


def extract_from_directory(image_dir, model_path="weights/best.pt", confidence=0.7):
    """Yield (group_id, {a,b,c: crop}) for every detected triplet in input images."""
    model = YOLO(model_path)
    for path in sorted(Path(image_dir).iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        image = cv2.imread(str(path))
        if image is None:
            print(f"[WARN] Cannot read image: {path.name}")
            continue
        try:
            triplets = get_triplet_crops(image, model, confidence)
        except ValueError as exc:
            print(f"[SKIP] {path.name}: {exc}")
            continue
        for group_idx, crops in triplets.items():
            yield f"{path.stem}_G{group_idx}", crops


if __name__ == "__main__":
    print("cropping.py is a shared module. Import extract_from_directory() from Thiol.py or Drug.py.")
