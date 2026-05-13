import io
import math

import numpy as np
from flask import Flask, render_template, request, send_file
from pdf2image import convert_from_bytes
from PIL import Image, ImageDraw

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB limit


# ---------------------------------------------------------------------------
# Cropping helpers
# ---------------------------------------------------------------------------

def tight_crop(img: Image.Image, margin: int = 15) -> Image.Image | None:
    arr = np.array(img)
    non_white = np.any(arr < 240, axis=2)
    rows = np.where(non_white.any(axis=1))[0]
    cols = np.where(non_white.any(axis=0))[0]
    if len(rows) == 0:
        return None
    return img.crop((
        max(0, cols[0] - margin),
        max(0, rows[0] - margin),
        min(img.width, cols[-1] + margin),
        min(img.height, rows[-1] + margin),
    ))


def crop_label_box(img: Image.Image) -> Image.Image | None:
    """ShipShopy: detect the dark-bordered rectangle and crop to it."""
    arr = np.array(img.convert("L"))
    dark = arr < 100
    border_rows = np.where(dark.sum(axis=1) > img.width * 0.3)[0]
    border_cols = np.where(dark.sum(axis=0) > img.height * 0.05)[0]
    if len(border_rows) == 0 or len(border_cols) == 0:
        return tight_crop(img)
    return img.crop((
        max(0, border_cols[0] - 3),
        max(0, border_rows[0] - 3),
        min(img.width, border_cols[-1] + 3),
        min(img.height, border_rows[-1] + 3),
    ))


def split_side_by_side(img: Image.Image) -> list[Image.Image]:
    """Delhivery 2-up: crop to content, then split at the vertical whitespace gap."""
    arr = np.array(img)
    non_white = np.any(arr < 240, axis=2)
    rows = np.where(non_white.any(axis=1))[0]
    cols = np.where(non_white.any(axis=0))[0]
    if len(rows) == 0:
        return []
    m = 10
    content = img.crop((
        max(0, cols[0] - m), max(0, rows[0] - m),
        min(img.width, cols[-1] + m), min(img.height, rows[-1] + m),
    ))
    # Single label if not wide enough for two
    if content.width <= content.height * 1.3:
        result = tight_crop(content)
        return [result] if result else []

    # Find vertical gap in middle third
    arr2 = np.array(content)
    col_has_content = np.any(arr2 < 240, axis=2).any(axis=0)
    mid_start, mid_end = content.width // 3, 2 * content.width // 3
    gap_start = gap_end = None
    in_gap = False
    for c in range(mid_start, mid_end):
        if not col_has_content[c]:
            if not in_gap:
                gap_start = c
                in_gap = True
        else:
            if in_gap:
                gap_end = c
                break

    split_col = (gap_start + gap_end) // 2 if (gap_start and gap_end) else content.width // 2
    left = tight_crop(content.crop((0, 0, split_col, content.height)))
    right = tight_crop(content.crop((split_col, 0, content.width, content.height)))
    return [lbl for lbl in [left, right] if lbl is not None]


# ---------------------------------------------------------------------------
# Per-page format detection and label extraction
# ---------------------------------------------------------------------------

def extract_labels(pdf_bytes: bytes) -> list[Image.Image]:
    pages_150 = convert_from_bytes(pdf_bytes, dpi=150)
    all_labels: list[Image.Image] = []

    for i, page in enumerate(pages_150):
        w, h = page.size
        arr = np.array(page)
        content_pixels = np.any(arr < 240, axis=2).sum()
        page_num = i + 1

        if w >= 1700 and h >= 2400:
            # ---- Format A: ShipShopy ----
            if content_pixels < 10_000:
                continue  # blank / browser-chrome page
            label = crop_label_box(page)
            if label:
                all_labels.append(label)

        elif w >= 1200 and h >= 1700 and content_pixels > 5_000:
            # ---- Format B: Delhivery (or invoice) ----
            page_hi = convert_from_bytes(pdf_bytes, dpi=300,
                                         first_page=page_num, last_page=page_num)[0]
            arr_hi = np.array(page_hi)
            non_white = np.any(arr_hi < 240, axis=2)
            rows = np.where(non_white.any(axis=1))[0]
            if len(rows) == 0:
                continue
            content_height_pct = (rows[-1] - rows[0]) / page_hi.height
            if content_height_pct > 0.6:
                continue  # likely invoice, skip
            labels = split_side_by_side(page_hi)
            all_labels.extend(labels)

        elif w <= 700 and h <= 950:
            # ---- Format C: Bluedart / eshipz ----
            page_hi = convert_from_bytes(pdf_bytes, dpi=300,
                                         first_page=page_num, last_page=page_num)[0]
            label = tight_crop(page_hi)
            if label:
                all_labels.append(label)

        else:
            # Unknown — try tight crop and include if content-rich
            label = tight_crop(page)
            if label and np.array(label).size > 10_000:
                all_labels.append(label)

    return all_labels


# ---------------------------------------------------------------------------
# Build the 2x2 A4 grid PDF
# ---------------------------------------------------------------------------

def build_grid_pdf(labels: list[Image.Image]) -> io.BytesIO:
    A4_W, A4_H = 2480, 3508
    cell_w, cell_h = A4_W // 2, A4_H // 2
    padding = 20
    positions = [(0, 0), (cell_w, 0), (0, cell_h), (cell_w, cell_h)]

    output_pages: list[Image.Image] = []
    num_pages = math.ceil(len(labels) / 4)

    for p in range(num_pages):
        canvas = Image.new("RGB", (A4_W, A4_H), "white")
        draw = ImageDraw.Draw(canvas)

        for slot in range(4):
            idx = p * 4 + slot
            if idx >= len(labels):
                break
            label = labels[idx]
            lw, lh = label.size
            ratio = min((cell_w - 2 * padding) / lw, (cell_h - 2 * padding) / lh)
            resized = label.resize((int(lw * ratio), int(lh * ratio)), Image.LANCZOS)
            cx, cy = positions[slot]
            x = cx + (cell_w - resized.width) // 2
            y = cy + (cell_h - resized.height) // 2
            canvas.paste(resized, (x, y))

        draw.line([(cell_w, 0), (cell_w, A4_H)], fill="#aaaaaa", width=4)
        draw.line([(0, cell_h), (A4_W, cell_h)], fill="#aaaaaa", width=4)
        output_pages.append(canvas)

    buf = io.BytesIO()
    output_pages[0].save(
        buf,
        format="PDF",
        save_all=True,
        append_images=output_pages[1:],
        resolution=300,
    )
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    files = request.files.getlist("pdfs")
    if not files:
        return "No files uploaded", 400

    all_labels: list[Image.Image] = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            continue
        pdf_bytes = f.read()
        all_labels.extend(extract_labels(pdf_bytes))

    if not all_labels:
        return "No labels found in the uploaded PDF(s).", 400

    grid_pdf = build_grid_pdf(all_labels)
    return send_file(
        grid_pdf,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="WNTR_Labels_2x2.pdf",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
