import importlib.util
from pathlib import Path

import streamlit as st

from modules.ball_detection import detect_balls, load_segmentation_model
from modules.depth_estimation import estimate_depth, load_depth_model
from modules.video_processor import get_video_info, read_frame
from ui.table import demo_metrics, table_svg

info_cached = st.cache_data(max_entries=3, show_spinner="Membaca video…")(get_video_info)
frame_cached = st.cache_data(max_entries=32, show_spinner=False)(read_frame)
yolo_cached = st.cache_resource(show_spinner="Memuat YOLO11-Seg…")(load_segmentation_model)
depth_cached = st.cache_resource(show_spinner="Memuat Depth Anything V2…")(load_depth_model)


def installed(name):
    return importlib.util.find_spec(name) is not None


def model_status():
    yolo = ("Bobot belum ada" if not Path(st.session_state.weights).exists()
            else "Siap dimuat" if installed("ultralytics") else "Ultralytics belum terpasang")
    depth = "Siap dimuat" if installed("transformers") and installed("torch") else "Dependensi belum ada"
    return yolo, depth


def topbar(title):
    yolo, depth = model_status()
    video = "Video dimuat" if st.session_state.get("video") else "Menunggu video"
    items = [(video, video == "Video dimuat"), (f"YOLO11-Seg: {yolo}", yolo == "Siap dimuat"),
             (f"Depth Anything V2: {depth}", depth == "Siap dimuat")]
    chips = "".join(f'<span><i class="{"ok" if ok else ""}"></i>{t}</span>' for t, ok in items)
    st.markdown(f'<div class="top"><b>{title}</b><div class="status">{chips}</div></div>', unsafe_allow_html=True)


def rows(pairs):
    body = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in pairs)
    st.markdown(f'<dl class="kv">{body}</dl>', unsafe_allow_html=True)


def video_section():
    main, side = st.columns([2.2, 1], gap="large")
    video = st.session_state.get("video")
    with main:
        if not video:
            up = st.file_uploader("Tarik rekaman permainan ke sini, atau pilih file",
                                  type=["mp4", "avi", "mov", "mkv"])
            if up:
                st.session_state.video = {"data": up.getvalue(), "name": up.name, "type": up.type}
                st.rerun()
        elif info_cached(video["data"]):
            st.video(video["data"], format=video["type"] or "video/mp4")
            if video["name"].lower().endswith((".avi", ".mkv")):
                st.caption("Browser mungkin tidak bisa memutar AVI/MKV. Analisis per frame tetap tersedia.")
        else:
            st.error("Video tidak dapat dibaca. Coba file lain.")
    with side:
        st.subheader("Informasi video")
        info = info_cached(video["data"]) if video else None
        rows([("Resolusi", f'{info["width"]} × {info["height"]}' if info else "–"),
              ("FPS", f'{info["fps"]:.2f}' if info else "–"),
              ("Durasi", f'{info["duration"]:.2f} dtk' if info else "–"),
              ("Jumlah frame", f'{info["frame_count"]:,}' if info else "–")])
        if video:
            st.caption(video["name"])
            if st.button("Ganti video", width="stretch"):
                del st.session_state["video"]
                st.session_state.pop("frame_no", None)
                st.rerun()


def current_frame():
    video = st.session_state.get("video")
    info = info_cached(video["data"]) if video else None
    if not info:
        return None
    last, n = info["frame_count"] - 1, 0
    if last > 0:
        n = st.slider("Frame", 0, last, min(st.session_state.get("frame_no", 0), last))
        st.session_state.frame_no = n
    return frame_cached(video["data"], n)


def show(image):
    st.image(image, width="stretch")


def demo(mode):
    show(table_svg(mode))
    st.caption("Data contoh untuk pratinjau desain, bukan hasil pengukuran dari video Anda.")


def original(frame):
    if frame is None:
        st.info("Unggah video di Dashboard atau Video Analysis untuk melihat frame.")
    else:
        show(frame)


def detection(frame):
    original(frame)
    if frame is None:
        return
    if model_status()[0] != "Siap dimuat":
        st.warning(f"Segmentasi belum bisa dijalankan. Periksa `{st.session_state.weights}` dan instalasi Ultralytics.")
    elif st.button("Jalankan segmentasi pada frame ini", type="primary"):
        try:
            # Ultralytics menganggap array sebagai BGR, sedangkan read_frame memberi RGB.
            result = detect_balls(yolo_cached(st.session_state.weights), frame[..., ::-1].copy(),
                                  st.session_state.conf)[0]
            show(result.plot()[..., ::-1])
            st.caption(f"{len(result.boxes)} objek terdeteksi pada frame ini (semua kelas).")
        except Exception as error:
            st.error(f"Segmentasi gagal: {error}")


def depth_view(frame):
    original(frame)
    if frame is None:
        return
    if model_status()[1] != "Siap dimuat":
        st.warning("Pasang `torch` dan `transformers` untuk menghitung depth map.")
    elif st.button("Buat depth map frame ini", type="primary"):
        try:
            from PIL import Image
            out = estimate_depth(depth_cached(st.session_state.depth_model), Image.fromarray(frame))
            show(out["depth"])
            st.caption("Kedalaman relatif, bukan jarak dalam meter.")
        except Exception as error:
            st.error(f"Depth estimation gagal: {error}")


def analytics():
    m = demo_metrics()
    st.subheader("Analitik")
    st.caption("Data contoh")
    rows([("Bola terdeteksi", 2), ("Status tracking", "2 ID aktif"),
          ("Kecepatan bola", f'{m["speed_px_s"]:.0f} px/s'), ("Arah lintasan", f'{m["angle_deg"]:.1f}°'),
          ("Sudut datang", f'{m["incident_angle_deg"]:.1f}°'), ("Sudut pantul", f'{m["reflection_angle_deg"]:.1f}°'),
          ("Selisih sudut", f'{m["absolute_difference_deg"]:.1f}°')])


def workspace():
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        st.subheader("Ruang analisis")
        frame = current_frame()
        names = ["Video asli", "Segmentasi YOLO", "Tracking", "Lintasan", "Sudut pantul", "Depth map"]
        tabs = st.tabs(names)
        with tabs[0]: original(frame)
        with tabs[1]: detection(frame)
        with tabs[2]: demo("tracking")
        with tabs[3]: demo("path")
        with tabs[4]: demo("angle")
        with tabs[5]: depth_view(frame)
    with side:
        analytics()


def single(kind):
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        if kind == "detect": detection(current_frame())
        elif kind == "depth": depth_view(current_frame())
        else: demo(kind)
    with side:
        analytics()


def _save(key):
    st.session_state[key] = st.session_state["_" + key]


def settings():
    st.text_input("Lokasi bobot YOLO11-Seg", st.session_state.weights, key="_weights", on_change=_save, args=("weights",))
    st.slider("Confidence minimum", 0.05, 0.95, st.session_state.conf, 0.05, key="_conf", on_change=_save, args=("conf",))
    st.text_input("Model Depth Anything V2", st.session_state.depth_model, key="_depth_model", on_change=_save, args=("depth_model",))
    st.caption("Pengaturan berlaku selama sesi browser ini.")
