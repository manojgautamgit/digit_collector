"""
image_processor.py
==================
Pure image-processing pipeline that converts a raw canvas drawing into
an MNIST-compatible 28×28 grayscale image and a flattened 784-value vector.

Pipeline
--------
1. Flatten RGBA alpha onto white background → grayscale
2. Invert colours  (MNIST: bright digit on black background)
3. Threshold noise
4. Tight bounding-box crop around the digit
5. Pad to square with margin  →  centred digit
6. Gaussian anti-aliasing
7. Resize to 28 × 28 (Lanczos)
8. Contrast-stretch to [0, 255]
9. Flatten to 784-element list
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps

# ── Constants ──────────────────────────────────────────────────────────────────

MNIST_SIZE       = 28          # Final output size (pixels per side)
MARGIN_FRACTION  = 0.15        # Padding around digit as fraction of bounding box
NOISE_THRESHOLD  = 10          # Pixel values below this are treated as background
BLUR_RADIUS      = 1.0         # Gaussian blur radius before downscaling


# ── Public API ─────────────────────────────────────────────────────────────────

class ProcessingError(ValueError):
    """Raised when the canvas image cannot be processed (e.g. blank canvas)."""


def process_canvas_image(
    source: Image.Image,
) -> tuple[Image.Image, Image.Image, list[int]]:
    """
    Convert a raw canvas drawing into MNIST-compatible data.

    Parameters
    ----------
    source : PIL.Image.Image
        Raw image from the drawing canvas (any size / colour mode).

    Returns
    -------
    original_grey : PIL.Image.Image
        Greyscale version of the source image (for UI display).
    mnist_image : PIL.Image.Image
        Processed 28 × 28 greyscale image (mode='L').
    pixel_values : list[int]
        Flattened list of 784 integers in [0, 255], row-major order.

    Raises
    ------
    ProcessingError
        If the canvas is blank or the digit cannot be detected.
    """
    # Step 1 – normalise to greyscale
    grey = _to_greyscale(source)
    original_grey = grey.copy()

    # Step 2 – invert so digit is bright on dark (MNIST convention)
    inverted = ImageOps.invert(grey)

    # Step 3 – check for blank canvas
    arr = np.asarray(inverted, dtype=np.uint8)
    if arr.max() < NOISE_THRESHOLD:
        raise ProcessingError(
            "The canvas appears to be blank. Please draw a digit first."
        )

    # Step 4 – tight crop around the digit's bounding box
    cropped = _tight_crop(inverted)

    # Step 5 – square pad + margin → centred digit
    squared = _pad_to_square_with_margin(cropped)

    # Step 6 – anti-aliasing blur before downscale
    blurred = squared.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))

    # Step 7 – resize to 28 × 28
    resized = blurred.resize((MNIST_SIZE, MNIST_SIZE), Image.LANCZOS)

    # Step 8 – contrast-stretch to full [0, 255] range
    mnist_image = _stretch_contrast(resized)

    # Step 9 – flatten to list[int] of length 784
    pixel_values = np.asarray(mnist_image, dtype=np.uint8).flatten().tolist()

    return original_grey, mnist_image, pixel_values


def validate_record(label: int, pixel_values: list[int]) -> None:
    """
    Validate a record before it is written to the CSV.

    Raises
    ------
    ValueError
        With a descriptive message if any constraint is violated.
    """
    # Label validation
    if not isinstance(label, int):
        raise ValueError(f"Label must be an integer; got {type(label).__name__}.")
    if label < 0 or label > 9:
        raise ValueError(f"Label must be in [0, 9]; got {label}.")

    # Pixel vector validation
    if len(pixel_values) != 784:
        raise ValueError(
            f"Expected 784 pixel values; got {len(pixel_values)}."
        )
    if any(v < 0 or v > 255 for v in pixel_values):
        raise ValueError("Pixel values must be in [0, 255].")


# ── Similarity check ──────────────────────────────────────────────────────────

# Threshold above which a drawing is considered "too similar" to a previous one
SIMILARITY_THRESHOLD = 0.80


def check_similarity(
    new_pixels: list[int],
    existing_vectors: list[dict],
) -> dict | None:
    """
    Compare *new_pixels* against every previously saved drawing by this user.

    Uses cosine similarity on the raw pixel vectors — fast, scale-invariant,
    and effective at catching copy-paste / identical strokes across digits.

    Parameters
    ----------
    new_pixels       : list[int]   — 784 pixel values of the new drawing
    existing_vectors : list[dict]  — from get_contributor_pixel_vectors()
                       each dict has {"label": int, "pixels": np.ndarray}

    Returns
    -------
    None
        if no existing drawing exceeds the similarity threshold.
    dict
        {"label": int, "similarity": float}  of the most similar match
        if any drawing exceeds SIMILARITY_THRESHOLD.
    """
    if not existing_vectors:
        return None

    import numpy as np

    new_vec = np.array(new_pixels, dtype=np.float32)
    new_norm = np.linalg.norm(new_vec)

    # All-black canvas guard — avoid division by zero
    if new_norm < 1e-6:
        return None

    best_score  = 0.0
    best_label  = -1

    for entry in existing_vectors:
        existing_vec  = entry["pixels"]
        existing_norm = np.linalg.norm(existing_vec)

        if existing_norm < 1e-6:
            continue

        cosine_sim = float(np.dot(new_vec, existing_vec) / (new_norm * existing_norm))

        if cosine_sim > best_score:
            best_score = cosine_sim
            best_label = entry["label"]

    if best_score >= SIMILARITY_THRESHOLD:
        return {"label": best_label, "similarity": best_score}

    return None


# ── Private helpers ────────────────────────────────────────────────────────────

def _to_greyscale(image: Image.Image) -> Image.Image:
    """Composite RGBA alpha onto white background, then convert to 'L'."""
    if image.mode == "RGBA":
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        bg.paste(image, mask=image.split()[3])
        image = bg.convert("RGB")
    if image.mode == "P":
        image = image.convert("RGB")
    return image.convert("L")


def _tight_crop(grey: Image.Image) -> Image.Image:
    """
    Return the tightest bounding box that contains all bright (digit) pixels.
    Works on an inverted image where the digit is white-on-black.
    """
    arr = np.asarray(grey, dtype=np.uint8)
    row_mask = arr.max(axis=1) >= NOISE_THRESHOLD
    col_mask = arr.max(axis=0) >= NOISE_THRESHOLD

    if not row_mask.any() or not col_mask.any():
        return grey   # nothing to crop; caller will catch blank canvas

    top    = int(np.argmax(row_mask))
    bottom = int(len(row_mask) - np.argmax(row_mask[::-1]))
    left   = int(np.argmax(col_mask))
    right  = int(len(col_mask) - np.argmax(col_mask[::-1]))

    return grey.crop((left, top, right, bottom))


def _pad_to_square_with_margin(image: Image.Image) -> Image.Image:
    """
    1. Embed the (possibly non-square) digit into a black square canvas.
    2. Add a percentage margin on each side so the digit stays centred
       and doesn't touch the border — matching MNIST's centring convention.
    """
    w, h = image.size
    side  = max(w, h)

    # Centre on a square black canvas
    square = Image.new("L", (side, side), 0)
    square.paste(image, ((side - w) // 2, (side - h) // 2))

    # Add margin
    margin   = max(1, int(side * MARGIN_FRACTION))
    new_side = side + 2 * margin
    padded   = Image.new("L", (new_side, new_side), 0)
    padded.paste(square, (margin, margin))

    return padded


def _stretch_contrast(image: Image.Image) -> Image.Image:
    """
    Linearly map pixel values so that min → 0 and max → 255.
    Ensures full dynamic range regardless of stroke pressure.
    """
    arr       = np.asarray(image, dtype=np.float32)
    lo, hi    = arr.min(), arr.max()
    if hi - lo < 1e-6:
        return image                                    # flat image; return as-is
    stretched = (arr - lo) / (hi - lo) * 255.0
    return Image.fromarray(stretched.astype(np.uint8), mode="L")
