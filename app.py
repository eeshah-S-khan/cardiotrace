"""CardioTrace - Streamlit workspace. Experimental prototype; see About tab."""
import numpy as np
import pandas as pd
import streamlit as st

from cardiotrace.config import Params
from cardiotrace.detection import detect_objects
from cardiotrace.export import DISCLAIMER, csv_bytes, png_bytes, summary_text
from cardiotrace.io_utils import SUPPORTED, load_image
from cardiotrace.measurements import measurements_table, summarize
from cardiotrace.preprocess import preprocess, select_channel, to_uint8
from cardiotrace.quality import quality_checks
from cardiotrace.spatial import grid_counts, heatmap_figure, rect_roi_stats
from cardiotrace.visualization import draw_overlay, draw_rect

st.set_page_config(page_title="CardioTrace", layout="wide")
st.title("CardioTrace")
st.caption("Experimental computer vision prototype for fluorescent object detection "
           "and spatial image analysis.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1. Image")
    up = st.file_uploader("Upload a fluorescence image", type=SUPPORTED)

    st.header("2. Preprocessing")
    channel = st.selectbox("Channel", ["auto", "gray", "red", "green", "blue"],
                           help="Colour images only. 'auto' = brightest channel.")
    denoise = st.slider("Noise reduction (Gaussian sigma)", 0.0, 5.0, 1.0, 0.5)
    bg = st.slider("Background subtraction radius (px, 0 = off)", 0, 100, 0, 5,
                   help="Set larger than your biggest object, or you will erase it.")
    clahe = st.checkbox("Contrast enhancement (CLAHE)", value=False)

    st.header("3. Detection")
    mode = st.radio("Threshold", ["otsu", "manual"], horizontal=True)
    manual_t = st.slider("Manual threshold (0-255)", 0, 255, 60, disabled=(mode == "otsu"))
    open_r = st.slider("Remove specks (opening radius, px)", 0, 5, 1)
    min_a, max_a = st.slider("Object area range (px)", 1, 20000, (30, 5000))
    min_c = st.slider("Minimum circularity (0 = off)", 0.0, 1.0, 0.0, 0.05)
    split = st.checkbox("Split touching objects (watershed)", value=False)
    split_d = st.slider("Split seed spacing (px)", 2, 30, 6, disabled=not split)

    st.header("4. Calibration (optional)")
    um = st.number_input("Micrometres per pixel (0 = unknown)", 0.0, 100.0, 0.0, 0.01)

params = Params(channel=channel, denoise_sigma=denoise, bg_radius=bg, clahe=clahe,
                threshold_mode=mode, manual_threshold=manual_t, open_radius=open_r,
                min_area=min_a, max_area=max_a, min_circularity=min_c,
                split_touching=split, split_min_distance=split_d, um_per_px=um)

tab_ws, tab_res, tab_sp, tab_about = st.tabs(
    ["Workspace", "Results", "Spatial analysis", "About / limitations"])

# ------------------------------------------------------------------ about
with tab_about:
    st.markdown(f"""
**Purpose.** A research-support prototype that finds *candidate fluorescent objects*
in microscopy images and measures their number, size and position.

**Inspiration.** Published rat myocardial-infarction studies that tracked
fluorescently labelled transplanted cells. CardioTrace is not affiliated with, or
endorsed by, the authors or their institutions, and uses none of their data.

**What it cannot tell you.** A bright object is not proof of a living, engrafted or
differentiated cell: dyes can leak to neighbouring cells, tissue autofluoresces, and
dead-cell debris stays fluorescent. Grid squares are not infarct / peri-infarct /
remote regions. Pixel measurements are not physical units unless you calibrate.

{DISCLAIMER}
""")

if up is None:
    with tab_ws:
        st.info("Upload a PNG, JPG or TIFF in the sidebar to begin. "
                "No image? Run `python -m cardiotrace.synthetic` to create a "
                "synthetic test image in `sample_images/`.")
    st.stop()

# ------------------------------------------------------------------ pipeline
try:
    img = load_image(up.getvalue(), up.name)
except ValueError as e:
    st.error(str(e))
    st.stop()

gray8 = to_uint8(select_channel(img.array, params.channel))
processed = preprocess(gray8, params)
result = detect_objects(processed, params)
df = measurements_table(result.labels, gray8)
summary = summarize(df, gray8.shape, params.um_per_px)

# ------------------------------------------------------------------ workspace
with tab_ws:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("File", img.filename)
    c2.metric("Size (px)", f"{img.width} x {img.height}")
    c3.metric("Data type / channels", f"{img.array.dtype} / {img.n_channels}")
    c4.metric("Candidate objects", summary["object_count"])
    for n in img.notes:
        st.warning(n)
    if max(img.width, img.height) > 4000:
        st.warning("Large image - sliders may feel slow. Consider cropping or downscaling.")
    for w in quality_checks(img.array, gray8):
        st.warning(w + " (preliminary computational check, not a validated QC metric)")
    if summary["object_count"] == 0:
        st.info("No objects detected with the current settings. Try lowering the "
                "threshold or minimum area.")

    o1, o2 = st.columns(2)
    show_c = o1.checkbox("Contours", True)
    show_i = o1.checkbox("Object IDs", True)
    show_p = o2.checkbox("Centroids", True)
    view = o2.radio("Overlay on", ["original", "processed"], horizontal=True)
    base = gray8 if view == "original" else processed
    overlay = draw_overlay(base, result.labels, df, show_c, show_p, show_i)

    a, b, c = st.columns(3)
    a.image(gray8, caption="Original (channel, 8-bit)", width="stretch")
    b.image(processed, caption="Processed", width="stretch")
    c.image(overlay, caption=f"Detections - threshold {result.threshold:.0f}",
            width="stretch")

# ------------------------------------------------------------------ results
with tab_res:
    st.subheader("Summary")
    st.json(summary)
    st.subheader("Object measurements (pixels)")
    st.dataframe(df, width="stretch")
    if len(df):
        hist, edges = np.histogram(df["area_px"], bins=min(20, max(len(df), 1)))
        st.subheader("Object size distribution (area, px)")
        st.bar_chart(pd.DataFrame({"objects": hist},
                                  index=[f"{int(e)}" for e in edges[:-1]]))
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download CSV", csv_bytes(df), "cardiotrace_objects.csv", "text/csv")
    d2.download_button("Download annotated image", png_bytes(overlay),
                       "cardiotrace_annotated.png", "image/png")
    d3.download_button("Download summary", summary_text(
        img.filename, params.to_dict(), summary, img.notes), "cardiotrace_summary.txt")

# ------------------------------------------------------------------ spatial
with tab_sp:
    st.warning("Grid cells are geometric, not anatomical. They do not represent "
               "infarct, peri-infarct or remote myocardium.")
    g1, g2 = st.columns(2)
    rows = g1.slider("Grid rows", 2, 20, 6)
    cols = g2.slider("Grid columns", 2, 20, 6)
    counts = grid_counts(df, gray8.shape, rows, cols)
    st.pyplot(heatmap_figure(gray8, counts))
    st.dataframe(pd.DataFrame(counts), width="stretch")

    st.subheader("Manual rectangular ROI")
    r1, r2, r3, r4 = st.columns(4)
    x0 = r1.number_input("x min", 0, img.width, 0)
    y0 = r2.number_input("y min", 0, img.height, 0)
    x1 = r3.number_input("x max", 0, img.width, img.width // 2)
    y1 = r4.number_input("y max", 0, img.height, img.height // 2)
    st.json(rect_roi_stats(df, x0, y0, x1, y1))
    st.image(draw_rect(overlay, x0, y0, x1, y1), caption="ROI on detections",
             width="stretch")