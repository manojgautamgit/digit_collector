"""
canvas_component.py
===================
Simple canvas helper using streamlit-drawable-canvas.
Returns the drawn image as a PIL RGBA image, or None if blank.

Install: pip install streamlit-drawable-canvas
"""
from __future__ import annotations
from PIL import Image
import numpy as np

def canvas_widget(digit: int, canvas_size: int = 340, brush_size: int = 22, key: str = "canvas"):
    """
    Renders a drawable canvas and returns a PIL Image when something is drawn, else None.
    """
    from streamlit_drawable_canvas import st_canvas  # type: ignore

    result = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=brush_size,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=canvas_size,
        width=canvas_size,
        drawing_mode="freedraw",
        key=key,
    )

    if result.image_data is None:
        return None

    arr = result.image_data.astype(np.uint8)   # RGBA uint8
    if arr[:, :, :3].max() < 10:               # blank canvas check
        return None

    return Image.fromarray(arr, mode="RGBA")
