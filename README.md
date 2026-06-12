# ✦ MNIST Dataset Collector
### Component 1 of 3 — Handwritten Digit Recognition System

A Streamlit application for drawing handwritten digits and generating
an MNIST-compatible CSV training dataset.

---

## Quick Start

```bash
# 1. Enter the project directory
cd digit_collector

# 2. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate.bat     # Windows CMD

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## Project Structure

```
digit_collector/
├── app.py                          # Streamlit UI — layout & orchestration
├── image_processor.py              # MNIST preprocessing pipeline
├── dataset_manager.py              # CSV read / write / statistics
├── canvas_component.py             # HTML5 drawing canvas widget
├── requirements.txt
├── README.md
└── handwritten_digits_dataset.csv  # Created automatically on first save
```

---

## How to Collect a Sample

1. **Draw** — Use the black canvas in the left column. Adjust brush size
   with the slider. The canvas uses white-on-black to match MNIST colour
   conventions.

2. **Copy** — Click **⎘ Copy image** inside the canvas toolbar. This
   copies a `data:image/png;base64,…` string to your clipboard.

3. **Paste** — Paste into the *"Paste canvas base64"* text area below
   the canvas.  *(Alternative: use the file uploader.)*

4. **Label** — Select the digit you drew from the drop-down (0–9).

5. **Process** — Click **⚙ Process Digit**. The centre column shows
   the original drawing, the 28×28 result, image stats, and the first
   20 flattened pixel values.

6. **Save** — Click **⬇ Save to Dataset** to append the record to the
   CSV. The dashboard (right column) updates immediately.

---

## Image Preprocessing Pipeline

| Step | Operation | Detail |
|------|-----------|--------|
| 1 | Normalise to greyscale | Composite RGBA alpha onto white; convert to mode `L` |
| 2 | Invert colours | MNIST stores digits as bright pixels on black background |
| 3 | Blank-canvas check | Rejects submissions with no visible digit content |
| 4 | Tight bounding-box crop | Removes surrounding black space |
| 5 | Square pad + margin | Centres digit; adds 15% margin on each side |
| 6 | Gaussian anti-aliasing | Blur radius 1.0 before downscale to suppress ringing |
| 7 | Lanczos resize → 28×28 | Highest-quality PIL downsampling filter |
| 8 | Contrast stretch → [0,255] | Linear remap so min=0, max=255 regardless of stroke weight |
| 9 | Flatten | Row-major ravel to `list[int]` of length 784 |

---

## CSV Format

File: `handwritten_digits_dataset.csv`

| Column | Name | Type | Range |
|--------|------|------|-------|
| 1 | `label` | int | 0–9 |
| 2 | `pixel_1` | int | 0–255 |
| 3 | `pixel_2` | int | 0–255 |
| … | … | … | … |
| 785 | `pixel_784` | int | 0–255 |

- **File creation**: headers written once when the file does not exist.
- **Appending**: every save adds exactly one row without touching existing rows.
- **Validation**: label range, pixel count (784), value range, and total
  column count (785) are checked before every write.

Sample rows:
```
label,pixel_1,pixel_2,...,pixel_784
7,0,0,12,...,0
3,0,4,55,...,0
```

---

## MNIST Compatibility

| Property | MNIST standard | This app |
|----------|---------------|----------|
| Width | 28 px | ✓ 28 px |
| Height | 28 px | ✓ 28 px |
| Colour mode | Greyscale | ✓ mode `L` |
| Value range | 0–255 | ✓ 0–255 |
| Digit colour | White on black | ✓ inverted in pipeline |
| Centring | CoM centred | ✓ bounding-box + margin |
| Anti-aliasing | Yes | ✓ Gaussian + Lanczos |
| Flattening | Row-major 784 | ✓ `numpy.ravel()` |

The generated CSV can be concatenated with the original MNIST CSV export
or used standalone for fine-tuning / transfer learning.

---

## Training Integration (Component 2)

```python
import pandas as pd, numpy as np

df = pd.read_csv("handwritten_digits_dataset.csv")
X  = df.drop("label", axis=1).values / 255.0   # shape (N, 784) — normalise to [0,1]
y  = df["label"].values                          # shape (N,)

# Reshape for CNN input
X_cnn = X.reshape(-1, 28, 28, 1)               # (N, 28, 28, 1)

# One-hot encode for categorical cross-entropy
from tensorflow.keras.utils import to_categorical
y_cat = to_categorical(y, num_classes=10)

# Train / val split
from sklearn.model_selection import train_test_split
X_tr, X_val, y_tr, y_val = train_test_split(
    X_cnn, y_cat, test_size=0.2, stratify=y, random_state=42
)
```

### Recommended minimum dataset size

| Use case | Samples per digit | Total |
|----------|------------------|-------|
| Proof of concept | 30 | 300 |
| Reasonable accuracy | 100 | 1 000 |
| Production ready | 500+ | 5 000+ |

### Tips for data quality

- Vary stroke thickness by adjusting the brush slider.
- Draw digits in different positions on the canvas.
- Include both careful and quickly-drawn examples.
- Aim for balanced counts across all 10 digits.

---

## Validation Rules

Before any record is written:

| Check | Requirement |
|-------|-------------|
| Label type | `int` |
| Label range | 0 ≤ label ≤ 9 |
| Pixel count | exactly 784 |
| Pixel range | 0 ≤ value ≤ 255 |
| Column total | 785 (label + pixels) |

Invalid records are rejected with a descriptive error message; the CSV
is never corrupted.
