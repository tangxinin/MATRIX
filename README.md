# MATRIX

Run `python main.py` to execute the three workflows:

- `samples/CRISPER/`: CNN image classification using `weights/model_cnn.keras`
- `samples/Thiol/`: YOLO chamber detection, position export, cropping, and Thiol decoding
- `samples/Drug/`: YOLO chamber detection, position export, cropping, and Drug prediction

## Layout

```text
zy_chip_new/
├── preprocessing.py       # CNN and YOLO image preprocessing
├── classification.py      # CNN prediction CSV
├── detection.py           # chamber detection and coordinate CSV
├── detection_geometry.py  # chip circle and chamber grouping logic
├── cropping.py             # crop a/b/c chambers from detection CSV (memory only)
├── Thiol.py                # fixed-threshold Thiol prediction
├── Drug.py                 # fixed-parameter Drug prediction
├── main.py                 # unified entry point
├── weights/
│   ├── model_cnn.keras     # add trained CNN weights
│   └── best.pt             # add trained YOLO weights
├── samples/
│   ├── CRISPER/
│   ├── Thiol/
│   └── Drug/
└── results/
```

Install dependencies with `pip install -r requirements.txt`, place both trained weight files in `weights/`, add images to the corresponding sample folders, and run `python main.py`.

Generated CSVs in `results/`:
- `CRISPER_classification.csv`: filename, CNN score and binary prediction
- `Thiol_chamber_positions.csv`: group/chamber labels and bounding-box coordinates used by cropping
- `Thiol_predictions.csv`: `Name,Pred` (`<image-stem>_G<group-number>`)
- `Drug_chamber_positions.csv`: group/chamber labels and bounding-box coordinates used by cropping
- `Drug_predictions.csv`: `Name,Pred` (`<image-stem>_G<group-number>`)

CNN preprocessing currently assumes 224 × 224 BGR images normalized to [0, 1]. Confirm this matches the preprocessing used when training the CNN. Detection coordinates refer to 1280 × 1280 standardized images; cropping applies the same transformation before extracting chambers. Model weights and sample images are not bundled.
