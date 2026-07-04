"""
app.py — MNIST Dataset Collector  (multi-user guided wizard)
=============================================================
Hosted Streamlit app that walks each contributor through drawing
every digit 0-9, one at a time, and saves each submission to a
shared CSV dataset.

Flow
----
  STEP 0  Welcome screen  →  user enters name
  STEP 1..10  Draw digit N  →  process  →  confirm  →  save  →  next
  STEP 11  Thank-you screen  (all 10 digits submitted)

Run:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import io
import re

import numpy as np
import streamlit as st
from PIL import Image

from canvas_component import canvas_widget
from dataset_manager import (
    append_record,
    ensure_dataset_exists,
    get_contributor_digits,
    get_contributor_pixel_vectors,
    get_statistics,
)
from image_processor import ProcessingError, check_similarity, process_canvas_image, validate_record

# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Digit Collector",
    page_icon="✦",
    layout="centered",          # wizard feels better centred
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════════════════════
# Global CSS  —  cyberpunk terminal aesthetic
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,300;0,400;0,600;0,700;1,400&display=swap');

:root {
  --bg:      #000;
  --surface: #0a0a0a;
  --panel:   #0d0d0d;
  --border:  #1c1c1c;
  --green:   #39FF14;
  --amber:   #ffb800;
  --red:     #ff3b3b;
  --blue:    #00cfff;
  --muted:   #3a3a3a;
  --text:    #b8b8b8;
  --font:    'IBM Plex Mono', monospace;
}

html, body, [class*="css"] {
  font-family: var(--font) !important;
  background: var(--bg) !important;
  color: var(--text) !important;
}

#MainMenu, footer, header { visibility: hidden; }

/* Tighter container for wizard layout */
.block-container {
  padding: 2rem 1.5rem 4rem !important;
  max-width: 760px !important;
}

/* Scanlines */
body::after {
  content: '';
  position: fixed; inset: 0; pointer-events: none; z-index: 9999;
  background: repeating-linear-gradient(
    0deg, transparent, transparent 3px,
    rgba(0,0,0,.07) 3px, rgba(0,0,0,.07) 4px
  );
}

/* ── Logo / wordmark ── */
.logo {
  font-size: 1.3rem; font-weight: 700; letter-spacing: .04em;
  color: var(--green);
  text-shadow: 0 0 24px rgba(57,255,20,.45);
}
.logo-sub {
  font-size: .58rem; letter-spacing: .28em; text-transform: uppercase;
  color: var(--muted); margin-top: .15rem;
}

/* ── Progress bar ── */
.progress-wrap {
  margin: 1.5rem 0 .5rem;
}
.progress-label {
  display: flex; justify-content: space-between;
  font-size: .6rem; letter-spacing: .15em; text-transform: uppercase;
  color: var(--muted); margin-bottom: .4rem;
}
.progress-track {
  height: 3px; background: var(--border); border-radius: 2px; overflow: hidden;
}
.progress-fill {
  height: 100%; background: var(--green);
  box-shadow: 0 0 8px rgba(57,255,20,.6);
  transition: width .5s ease;
  border-radius: 2px;
}
.digit-dots {
  display: flex; gap: 6px; margin-top: .6rem;
}
.dot {
  width: 28px; height: 28px; border-radius: 2px;
  display: flex; align-items: center; justify-content: center;
  font-size: .7rem; font-weight: 700;
  border: 1px solid var(--border);
  color: var(--muted);
  transition: all .25s;
}
.dot-done  { background: rgba(57,255,20,.12); border-color: var(--green);
             color: var(--green); }
.dot-active{ background: rgba(57,255,20,.06); border-color: var(--green);
             color: var(--green);
             box-shadow: 0 0 10px rgba(57,255,20,.3); }
.dot-future{ opacity: .35; }

/* ── Big digit target ── */
.target-digit {
  font-size: 6rem; font-weight: 700; line-height: 1;
  color: var(--green);
  text-shadow: 0 0 40px rgba(57,255,20,.5), 0 0 80px rgba(57,255,20,.2);
  text-align: center; letter-spacing: -.04em;
}
.target-label {
  font-size: .6rem; letter-spacing: .25em; text-transform: uppercase;
  color: var(--muted); text-align: center; margin-top: .4rem;
}

/* ── Section divider ── */
.sec-head {
  font-size: .58rem; font-weight: 700; letter-spacing: .22em;
  text-transform: uppercase; color: var(--green);
  border-bottom: 1px solid var(--border);
  padding-bottom: .4rem; margin-bottom: .8rem;
}

/* ── Info strips ── */
.info-strip {
  display: flex; gap: 1.8rem; flex-wrap: wrap;
  padding: .6rem 0; border-top: 1px solid var(--border); margin-top: .6rem;
}
.info-item { display: flex; flex-direction: column; }
.info-lbl  { font-size: .52rem; letter-spacing: .18em;
             text-transform: uppercase; color: var(--muted); }
.info-val  { font-size: .88rem; font-weight: 600; color: var(--text); }

/* ── Preview images ── */
.preview-row {
  display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: .8rem 0;
}
.preview-box {
  background: var(--panel); border: 1px solid var(--border);
  border-radius: 2px; padding: .6rem; text-align: center;
}
.preview-caption {
  font-size: .55rem; letter-spacing: .15em; text-transform: uppercase;
  color: var(--muted); margin-bottom: .4rem;
}

/* ── Status badges ── */
.badge {
  display: inline-block; font-size: .58rem; font-weight: 700;
  letter-spacing: .12em; text-transform: uppercase;
  padding: 3px 10px; border-radius: 1px;
}
.badge-ok  { background: rgba(57,255,20,.1); color: var(--green);
             border: 1px solid var(--green); }
.badge-err { background: rgba(255,59,59,.1); color: var(--red);
             border: 1px solid var(--red); }
.badge-info{ background: rgba(0,207,255,.08); color: var(--blue);
             border: 1px solid var(--blue); }

/* ── Welcome / finish cards ── */
.card {
  background: var(--panel); border: 1px solid var(--border);
  border-radius: 3px; padding: 2rem 2rem;
}

/* ── Input override ── */
div.stTextInput input {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 2px !important;
  color: var(--text) !important;
  font-family: var(--font) !important;
  font-size: .85rem !important;
  padding: .6rem .8rem !important;
}
div.stTextInput input:focus {
  border-color: var(--green) !important;
  box-shadow: 0 0 0 1px var(--green) !important;
}
div.stTextInput label { color: var(--muted) !important; font-size: .6rem !important;
  letter-spacing: .18em !important; text-transform: uppercase !important; }

div.stTextArea textarea {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: #4a4a4a !important;
  font-family: var(--font) !important;
  font-size: .62rem !important;
  border-radius: 2px !important;
}
div.stTextArea textarea:focus {
  border-color: var(--green) !important; color: var(--text) !important;
}

/* ── Button overrides ── */
div.stButton > button {
  font-family: var(--font) !important;
  font-size: .72rem !important; font-weight: 700 !important;
  letter-spacing: .12em !important; text-transform: uppercase !important;
  border-radius: 2px !important;
  border: 1.5px solid var(--green) !important;
  background: transparent !important; color: var(--green) !important;
  padding: .55rem 1.4rem !important;
  transition: background .15s, color .15s !important;
  width: 100% !important;
}
div.stButton > button:hover {
  background: var(--green) !important; color: #000 !important;
}
/* Danger / secondary button */
div.stButton > button[kind="secondary"] {
  border-color: var(--muted) !important; color: var(--muted) !important;
}
div.stButton > button[kind="secondary"]:hover {
  border-color: var(--red) !important; color: var(--red) !important;
  background: rgba(255,59,59,.08) !important;
}

div.stDownloadButton > button {
  font-family: var(--font) !important; font-size: .65rem !important;
  border-radius: 2px !important;
  border: 1px solid var(--muted) !important;
  background: transparent !important; color: var(--muted) !important;
  width: 100% !important;
}
div.stDownloadButton > button:hover {
  border-color: var(--green) !important; color: var(--green) !important;
}

/* File uploader */
div.stFileUploader {
  border: 1px dashed var(--border) !important;
  border-radius: 2px !important; background: var(--surface) !important;
}

hr { border-color: var(--border) !important; margin: 1rem 0 !important; }

/* Thank-you number grid */
.finish-grid {
  display: grid; grid-template-columns: repeat(5, 1fr);
  gap: 8px; margin: 1rem 0;
}
.finish-cell {
  background: rgba(57,255,20,.07);
  border: 1px solid var(--green);
  border-radius: 2px; text-align: center;
  padding: .6rem .2rem;
}
.finish-cell .fn { font-size: 1.4rem; font-weight: 700; color: var(--green); }
.finish-cell .ft { font-size: .55rem; color: var(--muted); margin-top: 2px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Session-state initialisation
# ══════════════════════════════════════════════════════════════════════════════

def _init_state() -> None:
    defaults = {
        # Wizard navigation
        "contributor_name":  "",       # set on welcome screen
        "current_digit":     0,        # 0-9; which digit we are collecting now
        "completed_digits":  set(),    # digits successfully saved this session
        "phase":             "welcome",# welcome | draw | done
        # Per-step working state
        "original_img":      None,
        "mnist_img":         None,
        "pixel_values":      None,
        "processed":         False,    # True once Process was clicked OK
        "error_msg":         "",
        "saved_this_step":   False,
        "similarity_warning": None,   # dict {label, similarity} or None
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()
ensure_dataset_exists()


# ══════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ══════════════════════════════════════════════════════════════════════════════

def _sanitise_name(raw: str) -> str:
    """Strip, collapse whitespace, remove non-alphanumeric except spaces/hyphens."""
    cleaned = re.sub(r"[^A-Za-z0-9 \-_']", "", raw.strip())
    return " ".join(cleaned.split())


def _load_pil(b64_string: str, uploaded) -> Image.Image | None:
    """Return RGBA PIL image from base64 string or file upload."""
    if uploaded is not None:
        return Image.open(uploaded).convert("RGBA")
    raw = b64_string.strip()
    if raw:
        if "," in raw:
            raw = raw.split(",", 1)[1]
        try:
            return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGBA")
        except Exception as exc:
            st.session_state.error_msg = f"Could not decode image: {exc}"
    return None


def _clear_drawing_state() -> None:
    """Reset per-digit working buffers (called when moving to next digit)."""
    st.session_state.original_img     = None
    st.session_state.mnist_img        = None
    st.session_state.pixel_values     = None
    st.session_state.processed        = False
    st.session_state.error_msg        = ""
    st.session_state.saved_this_step  = False
    st.session_state.similarity_warning = None


def _advance_to_next_digit() -> None:
    """Move to the next un-submitted digit, or mark session as done."""
    _clear_drawing_state()
    # Find next digit not yet completed
    all_done = set(range(10))
    remaining = sorted(all_done - st.session_state.completed_digits)
    if remaining:
        st.session_state.current_digit = remaining[0]
    else:
        st.session_state.phase = "done"


# ══════════════════════════════════════════════════════════════════════════════
# Shared UI components
# ══════════════════════════════════════════════════════════════════════════════

def _render_header() -> None:
    st.markdown("""
    <div style="border-bottom:1px solid #1c1c1c; padding-bottom:.6rem; margin-bottom:1rem;">
      <div class="logo">✦ DIGIT COLLECTOR</div>
      <div class="logo-sub">MNIST Dataset Builder · Community Edition</div>
    </div>
    """, unsafe_allow_html=True)


def _render_progress() -> None:
    """Dot-based progress bar showing which digits are done / active / pending."""
    completed = st.session_state.completed_digits
    current   = st.session_state.current_digit
    pct       = int(len(completed) / 10 * 100)

    dots_html = ""
    for d in range(10):
        if d in completed:
            cls = "dot dot-done"
            label = "✓"
        elif d == current:
            cls = "dot dot-active"
            label = str(d)
        else:
            cls = "dot dot-future"
            label = str(d)
        dots_html += f'<div class="{cls}">{label}</div>'

    st.markdown(f"""
    <div class="progress-wrap">
      <div class="progress-label">
        <span>Progress</span>
        <span>{len(completed)} / 10 digits</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:{pct}%"></div>
      </div>
      <div class="digit-dots">{dots_html}</div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE: WELCOME
# ══════════════════════════════════════════════════════════════════════════════

def render_welcome() -> None:
    _render_header()

    st.markdown("""
    <div class="card">
      <div style="font-size:1rem;font-weight:700;color:var(--green);margin-bottom:.6rem;">
        Welcome, contributor!
      </div>
      <div style="font-size:.75rem;line-height:1.9;color:var(--text);">
        You will be asked to draw each digit <b style="color:var(--green)">0 through 9</b>
        — one at a time — on a canvas.<br>
        Each drawing is automatically converted into an MNIST-compatible
        28 × 28 grayscale image and added to the shared training dataset.<br><br>
        <span style="color:var(--muted);">Takes about 3–5 minutes. Thank you for contributing!</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    name_input = st.text_input(
        "Your name (or nickname)",
        placeholder="e.g.  Ada Lovelace",
        max_chars=60,
        key="name_field",
    )

    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)

    if st.button("Begin →  Start drawing digits", key="btn_start"):
        cleaned = _sanitise_name(name_input)
        if len(cleaned) < 2:
            st.error("Please enter a name of at least 2 characters.")
        else:
            st.session_state.contributor_name = cleaned
            # Resume: check which digits this name already submitted
            already_done = get_contributor_digits(cleaned)
            st.session_state.completed_digits = already_done
            if len(already_done) == 10:
                st.session_state.phase = "done"
            else:
                st.session_state.phase         = "draw"
                remaining = sorted(set(range(10)) - already_done)
                st.session_state.current_digit = remaining[0]
            st.rerun()

    # ── Admin stats expander (collapsed by default) ───────────────────────────
    with st.expander("📊  Dataset statistics"):
        _render_stats_panel()


# ══════════════════════════════════════════════════════════════════════════════
# PHASE: DRAW
# ══════════════════════════════════════════════════════════════════════════════
# How data flows:
#   1. canvas_widget() renders an iframe with the HTML5 canvas.
#   2. When user clicks "Submit Digit" inside the iframe, the JS calls
#      window.parent.postMessage({type:"streamlit:setComponentValue", value: dataURL})
#      — the official Streamlit component protocol, no hacks needed.
#   3. components.html() returns that value to Python on the next rerun.
#   4. We process + save + advance in one go.
#
# The canvas_widget key changes each digit so Streamlit treats it as a new
# component and returns None until the user submits, preventing stale values.
# ══════════════════════════════════════════════════════════════════════════════

def render_draw_step() -> None:
    _render_header()

    name  = st.session_state.contributor_name
    digit = st.session_state.current_digit

    # ── Greeting + progress ───────────────────────────────────────────────────
    st.markdown(
        f'<div style="font-size:.65rem;color:var(--muted);margin-bottom:.2rem;">'
        f'Contributor: <span style="color:var(--text);">{name}</span></div>',
        unsafe_allow_html=True,
    )
    _render_progress()

    # ── Big target digit ──────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="margin:1.2rem 0 .6rem; text-align:center;">
      <div class="target-label">Draw this digit</div>
      <div class="target-digit">{digit}</div>
      <div style="font-size:.6rem;color:var(--muted);margin-top:.5rem;letter-spacing:.12em;">
        Draw on the canvas below, then click
        <b style="color:var(--green);">&#9881; Submit Digit</b>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Canvas ────────────────────────────────────────────────────────────────
    # canvas_widget returns a PIL RGBA Image when something is drawn, else None.
    # The key changes per digit so st_canvas resets automatically on advance.
    canvas_image = canvas_widget(
        digit=digit,
        canvas_size=340,
        brush_size=22,
        key=f"canvas_{digit}",
    )

    # ── Buttons ───────────────────────────────────────────────────────────────
    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)

    col_sub, col_clr, col_next = st.columns([2, 1, 2])
    with col_sub:
        btn_submit = st.button(
            "\u2699  Submit Digit",
            key=f"submit_{digit}",
            disabled=st.session_state.saved_this_step,
        )
    with col_clr:
        btn_redraw = st.button("\u21ba  Redraw", key=f"redraw_{digit}", type="secondary")
    _col_next = col_next  # populated in success block below

    # ── Error feedback ────────────────────────────────────────────────────────
    if st.session_state.error_msg:
        st.markdown(
            f'<div style="margin:.5rem 0;">'
            f'<span class="badge badge-err">\u2717 Error</span>'
            f'<span style="font-size:.7rem;color:var(--red);margin-left:.6rem;">'
            f'{st.session_state.error_msg}</span>'
            f'<span style="font-size:.65rem;color:var(--muted);margin-left:.5rem;">'
            f'\u2014 redraw and try again</span></div>',
            unsafe_allow_html=True,
        )

    # ── Redraw resets state ────────────────────────────────────────────────────
    if btn_redraw:
        _clear_drawing_state()
        st.rerun()

    # ── Submit: process → similarity check → validate → save ─────────────────
    if btn_submit and not st.session_state.saved_this_step:
        st.session_state.error_msg       = ""
        st.session_state.similarity_warning = None

        if canvas_image is None:
            st.session_state.error_msg = (
                f"Canvas is blank \u2014 please draw digit {digit} first."
            )
            st.rerun()
        else:
            try:
                orig, mnist, pixels = process_canvas_image(canvas_image)
                validate_record(digit, pixels)

                # ── Similarity check against all of this user's prior drawings ──
                existing = get_contributor_pixel_vectors(name)
                match    = check_similarity(pixels, existing)

                if match is not None:
                    # Too similar — warn and refuse to save
                    st.session_state.similarity_warning = match
                    st.session_state.original_img = orig
                    st.session_state.mnist_img    = mnist
                    st.session_state.pixel_values = pixels
                else:
                    # All good — save
                    append_record(name, digit, pixels)
                    st.session_state.original_img    = orig
                    st.session_state.mnist_img       = mnist
                    st.session_state.pixel_values    = pixels
                    st.session_state.saved_this_step = True
                    st.session_state.completed_digits.add(digit)

            except ProcessingError as exc:
                st.session_state.error_msg = str(exc)
            except ValueError as exc:
                st.session_state.error_msg = f"Validation failed: {exc}"
            except Exception as exc:
                st.session_state.error_msg = f"Unexpected error: {exc}"
            st.rerun()

    # ── Similarity warning banner (shown between buttons and success block) ────
    sw = st.session_state.similarity_warning
    if sw is not None:
        pct         = int(sw["similarity"] * 100)
        matched_lbl = sw["label"]
        st.markdown(f"""
        <div style="
          background: rgba(255,184,0,.08);
          border: 1.5px solid var(--amber);
          border-radius: 3px;
          padding: 1rem 1.25rem;
          margin: .75rem 0;
        ">
          <div style="font-family:var(--font);font-size:.65rem;font-weight:700;
               letter-spacing:.12em;text-transform:uppercase;color:var(--amber);
               margin-bottom:.4rem;">
            \u26a0  Drawing too similar to a previous submission
          </div>
          <div style="font-family:var(--font);font-size:.75rem;
               color:var(--text);line-height:1.8;">
            Your drawing for digit <b style="color:var(--green);">{digit}</b>
            is <b style="color:var(--amber);">{pct}% similar</b>
            to your earlier drawing for digit
            <b style="color:var(--green);">{matched_lbl}</b>.<br>
            This usually means you drew the same shape for multiple digits,
            which would reduce the quality of the training dataset.<br><br>
            <span style="color:var(--muted);">
              Please clear the canvas and draw digit
              <b style="color:var(--green);">{digit}</b>
              in a clearly different style before submitting again.
            </span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Success: show preview + continue button ───────────────────────────────
    if st.session_state.saved_this_step:
        mnist_img  = st.session_state.mnist_img
        orig_img   = st.session_state.original_img
        pixel_vals = st.session_state.pixel_values
        arr        = np.array(mnist_img, dtype=np.uint8)

        st.markdown(
            f'<div style="margin:.6rem 0 .8rem;">'
            f'<span class="badge badge-ok">✓ Saved</span>'
            f'<span style="font-size:.7rem;color:var(--green);margin-left:.6rem;">'
            f'Digit {digit} recorded successfully!</span></div>',
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<p style="font-size:.55rem;letter-spacing:.12em;'
                        'text-transform:uppercase;color:var(--muted);">Your drawing</p>',
                        unsafe_allow_html=True)
            st.image(orig_img, use_container_width=True)
        with col_b:
            st.markdown('<p style="font-size:.55rem;letter-spacing:.12em;'
                        'text-transform:uppercase;color:var(--muted);">MNIST 28×28</p>',
                        unsafe_allow_html=True)
            st.image(mnist_img.resize((224, 224), Image.NEAREST),
                     use_container_width=True)

        st.markdown(f"""
        <div class="info-strip">
          <div class="info-item"><span class="info-lbl">Size</span>
            <span class="info-val">28 × 28</span></div>
          <div class="info-item"><span class="info-lbl">Pixels</span>
            <span class="info-val">{len(pixel_vals)}</span></div>
          <div class="info-item"><span class="info-lbl">Range</span>
            <span class="info-val">{arr.min()} – {arr.max()}</span></div>
          <div class="info-item"><span class="info-lbl">Label</span>
            <span class="info-val" style="color:var(--green);font-size:1.1rem;">
            {digit}</span></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)

        remaining = sorted(set(range(10)) - st.session_state.completed_digits)
        if remaining:
            next_d = remaining[0]
            with _col_next:
                if st.button(f"→  Continue to digit {next_d}", key=f"next_{digit}"):
                    _advance_to_next_digit()
                    st.rerun()
        else:
            with _col_next:
                if st.button("→  See your results", key=f"finish_{digit}"):
                    _advance_to_next_digit()
                    st.rerun()



# ══════════════════════════════════════════════════════════════════════════════
# PHASE: DONE  (all 10 digits submitted)
# ══════════════════════════════════════════════════════════════════════════════

def render_done() -> None:
    _render_header()

    name = st.session_state.contributor_name

    st.markdown(f"""
    <div class="card" style="text-align:center;">
      <div style="font-size:2.5rem;color:var(--green);
           text-shadow:0 0 30px rgba(57,255,20,.5);margin-bottom:.4rem;">✦</div>
      <div style="font-size:1.1rem;font-weight:700;color:var(--green);margin-bottom:.4rem;">
        All done, {name}!
      </div>
      <div style="font-size:.75rem;color:var(--text);line-height:1.9;">
        You have successfully submitted all 10 handwritten digits.<br>
        Your contribution has been saved to the training dataset.<br>
        <span style="color:var(--muted);">Thank you for helping train the model!</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Show which digits were submitted
    st.markdown("<br>", unsafe_allow_html=True)
    cells = "".join(
        f'<div class="finish-cell">'
        f'<div class="fn">{d}</div>'
        f'<div class="ft">saved</div>'
        f'</div>'
        for d in range(10)
    )
    st.markdown(f'<div class="finish-grid">{cells}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sec-head">Dataset statistics</div>', unsafe_allow_html=True)
    _render_stats_panel()

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("← Start over with a different name", key="btn_restart"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# Stats panel  (reused in welcome and done screens)
# ══════════════════════════════════════════════════════════════════════════════

def _render_stats_panel() -> None:
    stats      = get_statistics()
    total      = stats["total"]
    per_digit  = stats["per_digit"]
    file_size  = stats["file_size_kb"]
    csv_path   = stats["dataset_path"]
    contribs   = stats["contributors"]

    st.markdown(f"""
    <div style="font-size:.62rem;color:var(--muted);line-height:2.1;margin-bottom:.6rem;">
      <span style="color:var(--green);font-size:1.4rem;font-weight:700;">{total:,}</span>
      &nbsp;total samples &nbsp;·&nbsp;
      <span style="color:var(--text);">{contribs}</span> contributors &nbsp;·&nbsp;
      <span style="color:var(--text);">{file_size:.1f} KB</span>
    </div>
    """, unsafe_allow_html=True)

    max_c = max(per_digit.values()) if total > 0 else 1
    bars  = ""
    for d in range(10):
        c   = per_digit[d]
        pct = int(c / max_c * 100) if max_c > 0 else 0
        bars += (
            f'<div style="display:flex;align-items:center;gap:8px;margin:2px 0;">'
            f'<span style="font-size:.6rem;color:var(--muted);width:12px;text-align:right;">{d}</span>'
            f'<div style="flex:1;height:7px;background:var(--border);border-radius:1px;overflow:hidden;">'
            f'  <div style="width:{pct}%;height:100%;background:var(--green);'
            f'  box-shadow:0 0 5px rgba(57,255,20,.4);border-radius:1px;"></div></div>'
            f'<span style="font-size:.58rem;color:var(--green);width:28px;">{c}</span>'
            f'</div>'
        )
    st.markdown(bars, unsafe_allow_html=True)

    # Google Sheets link (replaces local CSV download)
    if total > 0:
        st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
        sheet_url = stats["dataset_path"]
        st.markdown(
            f'<a href="{sheet_url}" target="_blank" style="'
            'font-family:IBM Plex Mono,monospace;font-size:.65rem;font-weight:700;'
            'letter-spacing:.1em;text-transform:uppercase;color:var(--muted);'
            'border:1px solid var(--muted);padding:6px 14px;border-radius:2px;'
            'text-decoration:none;display:inline-block;margin-top:.3rem;'
            '">&#9654;&nbsp;Open in Google Sheets</a>',
            unsafe_allow_html=True,
        )



# ══════════════════════════════════════════════════════════════════════════════
# Router — pick the right phase
# ══════════════════════════════════════════════════════════════════════════════

phase = st.session_state.phase

if phase == "welcome":
    render_welcome()
elif phase == "draw":
    render_draw_step()
elif phase == "done":
    render_done()
else:
    st.error(f"Unknown phase: {phase!r}")
