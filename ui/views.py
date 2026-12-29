import importlib.util
from pathlib import Path

import streamlit as st
import ast
import base64
import io

from PIL import Image
import streamlit.components.v1 as components

from modules.ball_detection import detect_balls, load_segmentation_model
from modules.depth_estimation import estimate_depth, load_depth_model
from modules.video_processor import get_video_info, read_frame
from modules.video_processor import process_video_bytes
from modules.table_calibration import compute_homography, detect_table_corners
import cv2
import numpy as np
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
                st.session_state.pop("analysis", None)
                st.session_state.pop("output_path", None)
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


def tracking_view(frame):
    if st.session_state.get("analysis") and st.session_state.get("output_path"):
        output_path = st.session_state.output_path
        if Path(output_path).exists():
            st.video(str(output_path))
        collisions = st.session_state.analysis.get("collision_events", [])
        cushions = st.session_state.analysis.get("cushion_events", [])
        if collisions:
            st.caption(f"{len(collisions)} kandidat tabrakan terdeteksi.")
        if cushions:
            st.caption(f"{len(cushions)} kandidat pantulan cushion terdeteksi.")

    video = st.session_state.get("video")
    if not video:
        st.info("Unggah video terlebih dahulu.")
        return
    if model_status()[0] != "Siap dimuat":
        st.warning("Bobot YOLO11-Seg belum tersedia atau Ultralytics belum terpasang.")
        return

    max_frames = st.number_input("Batas frame (0 = seluruh video)", min_value=0, max_value=10000,
                                 value=st.session_state.get("process_max_frames", 0), step=100)
    st.session_state.process_max_frames = int(max_frames)
    st.checkbox("Aktifkan Depth Anything V2", key="depth_enabled")
    col_size, col_stride = st.columns(2)
    with col_size:
        st.select_slider("Resolusi depth", options=[256, 384, 512, 640],
                         value=st.session_state.depth_size, key="_depth_size")
    with col_stride:
        st.number_input("Frame depth setiap", min_value=1, max_value=30,
                        value=st.session_state.depth_stride, key="_depth_stride")
    st.session_state.depth_size = st.session_state["_depth_size"]
    st.session_state.depth_stride = int(st.session_state["_depth_stride"])
    if st.button("Proses video offline", type="primary"):
        try:
            calibration = st.session_state.get("calibration")
            video_name = video["name"]
            homography = calibration.get(video_name, {}).get("homography") if calibration else None
            table_width_cm = calibration.get(video_name, {}).get("table_width_cm") if calibration else None
            table_height_cm = calibration.get(video_name, {}).get("table_height_cm") if calibration else None
            ball_diameter_cm = calibration.get(video_name, {}).get("ball_diameter_cm") if calibration else None
            table_size = calibration.get(video_name, {}).get("table_size", (284.0, 142.0)) if calibration else (284.0, 142.0)
            if homography is None:
                st.warning("Kalibrasi belum disimpan untuk video ini. Collision, cushion, dan satuan fisik dinonaktifkan.")
            depth_pipeline = None
            if st.session_state.depth_enabled:
                if model_status()[1] != "Siap dimuat":
                    raise RuntimeError("Dependency Depth Anything belum tersedia.")
                depth_pipeline = depth_cached(st.session_state.depth_model)
            progress = st.progress(0, text="Memproses frame...")
            def update_progress(current, total):
                progress.progress(min(current / max(total, 1), 1.0),
                                  text=f"Memproses frame {current}/{total}")
            model = yolo_cached(st.session_state.weights)
            analysis = process_video_bytes(
                video["data"],
                model,
                confidence=st.session_state.conf,
                homography=homography,
                progress_callback=update_progress,
                max_frames=int(max_frames) if int(max_frames) > 0 else None,
                depth_pipeline=depth_pipeline,
                depth_stride=st.session_state.depth_stride,
                depth_size=st.session_state.depth_size,
                table_size=tuple(table_size),
                ball_diameter_cm=ball_diameter_cm,
                table_width_cm=table_width_cm,
                table_height_cm=table_height_cm,
            )
            st.session_state.analysis = analysis
            st.session_state.output_path = analysis["output_path"]
            progress.progress(1.0, text="Pemrosesan selesai")
            st.rerun()
        except Exception as error:
            st.error(f"Pemrosesan video gagal: {error}")


def trajectory_view():
    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("Jalankan pemrosesan video terlebih dahulu untuk melihat trajektori aktual.")
        return
    output_path = st.session_state.get("output_path")
    if output_path and Path(output_path).exists():
        st.video(str(output_path))

    track_history = analysis.get("track_history", {})
    if not track_history:
        st.caption("Tidak ada riwayat trajektori yang terbentuk.")
        return

    position_rows = analysis.get("position_rows", [])
    rows = []
    if position_rows:
        for row in position_rows:
            rows.append({
                "Frame": row["frame"],
                "Waktu (dtk)": row["time_s"],
                "Track ID": row["track_id"],
                "Identitas": row["identity"],
                "X piksel": row["pixel_x"],
                "Y piksel": row["pixel_y"],
                "X meja": row["table_x"],
                "Y meja": row["table_y"],
                "Satuan": row["unit"],
                "Kecepatan (m/s)": row["speed_m_s"],
                "Arah (deg)": row["direction_deg"],
            })
    else:
        for track_id, history in track_history.items():
            role = analysis.get("track_roles", {}).get(track_id, "unknown")
            for frame_index, point in enumerate(history):
                rows.append({
                    "Frame": None,
                    "Track ID": track_id,
                    "Identitas": role,
                    "X piksel": round(float(point[0]), 2),
                    "Y piksel": round(float(point[1]), 2),
                })
    st.subheader("Riwayat trajektori aktual")
    st.dataframe(rows, width="stretch", hide_index=True)
    from modules.export_results import position_csv, event_csv
    video = st.session_state.get("video")
    video_name = video["name"] if video else None
    calibration = st.session_state.get("calibration", {}).get(video_name, {})
    export_metadata = {
        "video": video_name,
        "calibration_status": calibration.get("calibration_status", "none"),
        "table_width_cm": calibration.get("table_width_cm"),
        "table_height_cm": calibration.get("table_height_cm"),
        "ball_diameter_cm": calibration.get("ball_diameter_cm"),
        "depth_enabled": st.session_state.get("depth_enabled", False),
        "depth_stride": st.session_state.get("depth_stride"),
        "depth_size": st.session_state.get("depth_size"),
    }
    position_text = position_csv(
        analysis.get("position_rows", []),
        export_metadata,
    )
    event_text = event_csv(
        analysis.get("collision_events", []),
        analysis.get("cushion_events", []),
        export_metadata,
    )
    st.download_button(
        "Unduh posisi bola per frame (CSV)",
        position_text,
        file_name="smart_billiard_positions.csv",
        mime="text/csv",
        key="download_positions",
    )
    st.download_button(
        "Unduh collision dan cushion (CSV)",
        event_text,
        file_name="smart_billiard_events.csv",
        mime="text/csv",
        key="download_events",
    )


def angle_view():
    analysis = st.session_state.get("analysis")
    if not analysis:
        st.info("Jalankan pemrosesan video terlebih dahulu untuk melihat sudut aktual.")
        return
    cushion_events = analysis.get("cushion_events", [])
    if not cushion_events:
        st.info("Belum ada pantulan cushion tervalidasi.")
        return

    st.subheader("Sudut pantulan aktual")
    st.dataframe([
        {
            "Frame": event["frame"],
            "Track ID": event["track_id"],
            "Cushion": event["side"],
            "Sudut datang": round(event["incident_angle_deg"], 2),
            "Sudut pantul": round(event["reflection_angle_deg"], 2),
            "Selisih": round(event["absolute_difference_deg"], 2),
        }
        for event in cushion_events
    ], width="stretch", hide_index=True)


def depth_view(frame):
    original(frame)
    if frame is None:
        return
    if model_status()[1] != "Siap dimuat":
        st.warning("Pasang `torch` dan `transformers` untuk menghitung depth map.")
    elif st.button("Buat depth map frame ini", type="primary"):
        try:
            import time
            started = time.perf_counter()
            out = estimate_depth(
                depth_cached(st.session_state.depth_model),
                frame,
                inference_size=st.session_state.depth_size,
                color_format="RGB",
            )
            left, right = st.columns(2)
            with left:
                st.caption("Depth grayscale")
                show(out["depth_gray"])
            with right:
                st.caption("Depth berwarna")
                show(out["depth_color"])
            st.caption(
                f"Estimasi kedalaman relatif; bukan jarak meter. "
                f"Dimensi {out['shape'][1]} x {out['shape'][0]}, "
                f"inferensi {out['inference_seconds']:.3f} dtk."
            )
        except Exception as error:
            st.error(f"Depth estimation gagal: {error}")


def analytics():
    st.subheader("Analitik")
    analysis = st.session_state.get("analysis")
    if not analysis:
        st.caption("Belum ada hasil pemrosesan video.")
        rows([("Bola terdeteksi", "-"), ("Status tracking", "-"),
              ("Tabrakan", "-"), ("Pantulan", "-")])
        return
    collisions = analysis.get("collision_events", [])
    cushions = analysis.get("cushion_events", [])
    roles = analysis.get("track_roles", {})
    cue_count = sum(1 for role in roles.values() if role == "cue")
    object_count = sum(1 for role in roles.values() if role == "object")
    angle_pairs = [f'{event["incident_angle_deg"]:.1f} / {event["reflection_angle_deg"]:.1f}'
                   for event in cushions[-3:]]
    rows([("Bola terdeteksi", len(set(roles))), ("Cue ball", cue_count),
          ("Object ball", object_count), ("Tabrakan", len(collisions)),
          ("Pantulan cushion", len(cushions)),
          ("Sudut masuk/pantul", ", ".join(angle_pairs) if angle_pairs else "-")])


def workspace():
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        st.subheader("Ruang analisis")
        frame = current_frame()
        names = ["Video asli", "Segmentasi YOLO", "Tracking", "Lintasan", "Sudut pantul", "Depth map"]
        tabs = st.tabs(names)
        with tabs[0]: original(frame)
        with tabs[1]: detection(frame)
        with tabs[2]: tracking_view(frame)
        with tabs[3]: trajectory_view()
        with tabs[4]: angle_view()
        with tabs[5]: depth_view(frame)
    with side:
        analytics()


def single(kind):
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        if kind == "detect": detection(current_frame())
        elif kind == "depth": depth_view(current_frame())
        elif kind == "path": trajectory_view()
        elif kind == "angle": angle_view()
        else: demo(kind)
    with side:
        analytics()


def _save(key):
    st.session_state[key] = st.session_state["_" + key]


def settings():
    st.text_input("Lokasi bobot YOLO11-Seg", st.session_state.weights, key="_weights", on_change=_save, args=("weights",))
    st.slider("Confidence minimum", 0.05, 0.95, st.session_state.conf, 0.05, key="_conf", on_change=_save, args=("conf",))
    st.text_input("Model Depth Anything V2", st.session_state.depth_model, key="_depth_model", on_change=_save, args=("depth_model",))
    st.checkbox("Aktifkan Depth Anything V2", key="depth_enabled")
    st.select_slider("Resolusi inferensi depth", options=[256, 384, 512, 640],
                     value=st.session_state.depth_size, key="_settings_depth_size")
    st.number_input("Sampling frame depth", min_value=1, max_value=30,
                    value=st.session_state.depth_stride, key="_settings_depth_stride")
    st.session_state.depth_size = st.session_state["_settings_depth_size"]
    st.session_state.depth_stride = int(st.session_state["_settings_depth_stride"])
    st.subheader("Kalibrasi meja")
    video = st.session_state.get("video")
    if not video:
        st.info("Unggah video sebelum melakukan kalibrasi.")
        st.caption("Pengaturan berlaku selama sesi browser ini.")
        return

    video_name = video["name"]
    frame = current_frame()
    calibration = st.session_state.setdefault("calibration", {})
    saved = calibration.get(video_name, {})

    st.caption("Kalibrasi terikat pada video: " + video_name)
    table_width_cm = st.number_input("Panjang area permainan (cm)", min_value=1.0,
                                     value=float(saved.get("table_width_cm", 284.0)), step=1.0)
    table_height_cm = st.number_input("Lebar area permainan (cm)", min_value=1.0,
                                      value=float(saved.get("table_height_cm", 142.0)), step=1.0)
    ball_diameter_cm = st.number_input("Diameter bola (cm)", min_value=1.0,
                                       value=float(saved.get("ball_diameter_cm", 5.7)), step=0.1)

    if frame is not None:
        if st.button("Deteksi otomatis empat sudut"):
            corners = detect_table_corners(frame)
            if corners is None:
                st.warning("Empat sudut meja tidak terdeteksi otomatis.")
            else:
                st.session_state.auto_corners = corners.tolist()
                st.success("Sudut meja terdeteksi. Periksa urutan titik sebelum menyimpan.")
                preview = frame.copy()
                for corner in corners:
                    cv2.circle(preview, tuple(map(int, corner)), 10, (80, 255, 180), -1)
                show(preview)

    image_defaults = saved.get("image_points", st.session_state.get("image_points"))
    if not image_defaults:
        image_defaults = [[0, 0], [640, 0], [640, 480], [0, 480]]
    table_defaults = saved.get("table_points", st.session_state.get("table_points"))
    if not table_defaults:
        table_defaults = [[0, 0], [table_width_cm, 0],
                          [table_width_cm, table_height_cm], [0, table_height_cm]]

    if frame is not None:
        query_points = []
        for index in range(4):
            x_key = f"cal_x{index}"
            y_key = f"cal_y{index}"
            try:
                query_x = float(st.query_params.get(x_key))
                query_y = float(st.query_params.get(y_key))
                query_points.append([query_x, query_y])
            except (TypeError, ValueError):
                if index < len(image_defaults):
                    query_points.append(image_defaults[index])

        if len(query_points) == 4:
            image_defaults = query_points

        max_x, max_y = frame.shape[1], frame.shape[0]
        cols = st.columns(4)
        adjusted_points = []
        labels = ["TL", "TR", "BR", "BL"]
        for index, label in enumerate(labels):
            with cols[index]:
                x = st.number_input(f"{label} X", min_value=0.0, max_value=float(max_x),
                                    value=float(image_defaults[index][0]), step=1.0,
                                    key=f"corner_x_{video_name}_{index}")
                y = st.number_input(f"{label} Y", min_value=0.0, max_value=float(max_y),
                                    value=float(image_defaults[index][1]), step=1.0,
                                    key=f"corner_y_{video_name}_{index}")
                adjusted_points.append([x, y])

        preview = frame.copy()
        for index, point in enumerate(adjusted_points):
            cv2.circle(preview, tuple(map(int, point)), 12, (80, 255, 180), -1)
            cv2.putText(preview, labels[index], (int(point[0]) + 14, int(point[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        show(preview)
        rgb_preview = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
        success, jpeg = cv2.imencode(".jpg", rgb_preview)
        if success:
            image_data = base64.b64encode(jpeg.tobytes()).decode("ascii")
            canvas_html = f"""
            <canvas id="calibrationCanvas" style="max-width:100%;border:1px solid #4b675d"></canvas>
            <script>
            const canvas=document.getElementById('calibrationCanvas');
            const ctx=canvas.getContext('2d');
            const img=new Image();
            img.onload=function(){{
              const maxWidth=900;
              const scale=Math.min(1,maxWidth/img.naturalWidth);
              canvas.width=img.naturalWidth*scale;
              canvas.height=img.naturalHeight*scale;
              ctx.drawImage(img,0,0,canvas.width,canvas.height);
            }};
            img.src='data:image/jpeg;base64,{image_data}';
            canvas.onclick=function(event){{
              const rect=canvas.getBoundingClientRect();
              const px=(event.clientX-rect.left)*{max_x}/rect.width;
              const py=(event.clientY-rect.top)*{max_y}/rect.height;
              const params=new URL(window.parent.location.href).searchParams;
              let selected=0;
              for(let i=0;i<4;i++) {{
                if(!params.has('cal_x'+i)||!params.has('cal_y'+i)) {{ selected=i; break; }}
              }}
              params.set('cal_x'+selected,px.toFixed(1));
              params.set('cal_y'+selected,py.toFixed(1));
              const url=new URL(window.parent.location.href);
              url.search=params.toString();
              window.parent.location.href=url.toString();
            }};
            </script>
            """
            components.html(canvas_html, height=min(700, int(max_y / max(max_x, 1) * 900) + 20))
        st.caption("Klik pada kanvas menandai satu titik berikutnya: TL, TR, BR, BL. Koordinat dikonversi kembali ke piksel frame asli.")

    image_text = st.text_input("Titik gambar (TL,TR,BR,BL)", str(adjusted_points if frame is not None else image_defaults),
                               disabled=False)
    table_text = st.text_input("Titik meja cm (TL,TR,BR,BL)",
                               str([[0, 0], [table_width_cm, 0],
                                    [table_width_cm, table_height_cm], [0, table_height_cm]]))
    if st.button("Simpan kalibrasi homography"):
        try:
            image_points = np.asarray(ast.literal_eval(image_text), dtype=np.float32)
            table_points = np.asarray(ast.literal_eval(table_text), dtype=np.float32)
            from modules.table_calibration import validate_calibration_points, validate_physical_size
            valid, reason = validate_calibration_points(image_points, table_points)
            if not valid:
                raise ValueError(reason)
            valid_size, size_reason = validate_physical_size(
                table_width_cm, table_height_cm, ball_diameter_cm
            )
            if not valid_size:
                raise ValueError(size_reason)
            homography, _ = compute_homography(image_points, table_points)
            calibration[video_name] = {
                "frame": st.session_state.get("frame_no", 0),
                "image_points": image_points.tolist(),
                "table_points": table_points.tolist(),
                "table_width_cm": float(table_width_cm),
                "table_height_cm": float(table_height_cm),
                "ball_diameter_cm": float(ball_diameter_cm),
                "table_size": (float(table_width_cm), float(table_height_cm)),
                "homography": homography,
                "calibration_status": "physical",
            }
            st.session_state.calibration = calibration
            st.success("Homography dan ukuran fisik berhasil disimpan untuk video ini.")
            preview_svg = (
                '<svg width="520" height="280" viewBox="0 0 520 280">'
                '<rect x="30" y="30" width="460" height="220" rx="12" fill="#1D5A45" stroke="#E8E6E1" stroke-width="6"/>'
                '<rect x="70" y="70" width="380" height="140" fill="#2F9670" opacity=".35"/>'
                '<text x="260" y="250" text-anchor="middle" fill="#E8E6E1" font-size="16">'
                f'{table_width_cm:.1f} cm x {table_height_cm:.1f} cm</text></svg>'
            )
            st.markdown(preview_svg, unsafe_allow_html=True)
        except Exception as error:
            st.error(f"Kalibrasi gagal: {error}")
    st.caption("Pengaturan berlaku selama sesi browser ini.")
