import streamlit as st

from ui import views
from ui.theme import CSS

st.set_page_config(page_title="Smart Billiard Coach", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
for key, value in {"weights": "models/billiard_yolo11_seg.pt", "conf": 0.25,
                   "depth_model": "depth-anything/Depth-Anything-V2-Small-hf",
                   "depth_enabled": False, "depth_stride": 5,
                   "depth_size": 384}.items():
    st.session_state.setdefault(key, value)

PAGES = {"Dashboard": "dashboard", "Video Analysis": "video_library", "Ball Detection": "target",
         "Trajectory Analysis": "timeline", "Reflection Angle": "square_foot",
         "Depth Estimation": "layers", "Settings": "settings"}

with st.sidebar:
    st.markdown('<div class="brand"><svg width="28" height="28" viewBox="0 0 28 28">'
                '<circle cx="14" cy="14" r="13" fill="#2F9670"/><circle cx="14" cy="14" r="6" fill="#F2EFE6"/>'
                '</svg>Smart Billiard Coach</div>', unsafe_allow_html=True)
    page = st.radio("Navigasi", list(PAGES), label_visibility="collapsed",
                    format_func=lambda p: f":material/{PAGES[p]}: {p}")

views.topbar(page)
if page == "Dashboard":
    views.video_section()
    views.workspace()
elif page == "Video Analysis":
    views.video_section()
    st.subheader("Penjelajah frame")
    views.original(views.current_frame())
elif page == "Settings":
    views.settings()
else:
    views.single({"Ball Detection": "detect", "Trajectory Analysis": "path",
                  "Reflection Angle": "angle", "Depth Estimation": "depth"}[page])
