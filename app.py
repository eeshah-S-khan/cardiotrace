"""CardioTrace - Streamlit app, version 1: upload and preview."""
import numpy as np
import streamlit as st

from cardiotrace.io_utils import SUPPORTED, load_image

st.set_page_config(page_title="CardioTrace", layout="wide")
st.title("CardioTrace")
st.caption("Experimental computer vision prototype for fluorescent object "
           "detection and spatial image analysis.")

up = st.file_uploader("Upload a fluorescence image", type=SUPPORTED)
if up is None:
    st.info("Upload a PNG, JPG or TIFF to begin.")
    st.stop()

try:
    img = load_image(up.getvalue(), up.name)
except ValueError as e:
    st.error(str(e))
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("File", img.filename)
c2.metric("Size (px)", f"{img.width} x {img.height}")
c3.metric("Data type", str(img.array.dtype))
c4.metric("Channels", img.n_channels)
for n in img.notes:
    st.warning(n)

preview = img.array
if preview.dtype != np.uint8:  # simple preview scaling; Phase 3 does this properly
    top = float(preview.max()) or 1.0
    preview = (preview.astype(np.float32) / top * 255).astype(np.uint8)
st.image(preview, caption=img.filename, width="stretch")