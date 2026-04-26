from datetime import datetime
from pathlib import Path
from io import BytesIO
import base64
import json
import uuid

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from court_line_detector import CourtLineDetector
from court_point_editor_component import court_point_editor
from presentation_component import tennis_presentation
from tennis_analyzer import analyze_video


APP_DIR = Path(__file__).resolve().parent
RUNS_DIR = APP_DIR / "output" / "runs"
INPUTS_DIR = APP_DIR / "inputs"
PREVIEW_DIR = APP_DIR / "output" / "preview_inputs"


def _save_uploaded_file(uploaded_file, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    target_path = target_dir / f"input{suffix}"
    target_path.write_bytes(uploaded_file.getbuffer())
    return target_path


def _save_preview_upload(uploaded_file) -> Path:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    stable_id = abs(hash((uploaded_file.name, uploaded_file.size)))
    target_path = PREVIEW_DIR / f"preview_{stable_id}{suffix}"
    target_path.write_bytes(uploaded_file.getbuffer())
    return target_path


def _render_summary(summary: dict):
    cols = st.columns(5)
    cols[0].metric("Frames", summary["frames"])
    cols[1].metric("2 Players", summary["frames_2_players"])
    cols[2].metric("Ball Frames", summary["frames_ball"])
    cols[3].metric("Ball Detection Rate", summary["ball_det_rate"])
    cols[4].metric("Effective FPS", summary["eff_fps"])
    st.caption(f"Average inference time: {summary['avg_ms']} ms/frame")


def _video_bytes(video_path: str | None):
    if not video_path:
        return None
    path = Path(video_path)
    if not path.exists():
        return None
    return path.read_bytes()


def _load_json(path: str | None):
    if not path:
        return None
    file_path = Path(path)
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text())


@st.cache_data(show_spinner=False)
def _presentation_history():
    runs = []
    if not RUNS_DIR.exists():
        return runs
    for data_path in sorted(RUNS_DIR.glob("*/presentation_data.json"), reverse=True):
        run_dir = data_path.parent
        payload = _load_json(str(data_path)) or {}
        summary = payload.get("summary", {})
        metadata = payload.get("metadata", {})
        label = (
            f"{run_dir.name} · "
            f"{summary.get('frames', '?')} frames · "
            f"ball {summary.get('ball_det_rate', '?')}"
        )
        runs.append({
            "label": label,
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "presentation_data": str(data_path),
            "annotated_video": str(run_dir / "annotated_web.mp4")
                if (run_dir / "annotated_web.mp4").exists()
                else str(run_dir / "annotated.mp4"),
            "overlay_image": str(run_dir / "player_positions_overlay.png")
                if (run_dir / "player_positions_overlay.png").exists()
                else None,
            "input_path": metadata.get("input_path"),
            "summary": summary,
        })
    return runs


def _load_shot_card(image_path: str, card_size: tuple[int, int] = (320, 420)) -> Image.Image:
    """
    Pad each shot image into a fixed-size card so the gallery keeps a consistent
    aspect ratio while preserving the original pose crop.
    """
    target_w, target_h = card_size
    src = Image.open(image_path).convert("RGB")
    scale = min(target_w / src.width, target_h / src.height)
    resized = src.resize(
        (max(1, int(src.width * scale)), max(1, int(src.height * scale))),
        Image.Resampling.LANCZOS,
    )

    canvas = Image.fromarray(np.zeros((target_h, target_w, 3), dtype=np.uint8))
    offset_x = (target_w - resized.width) // 2
    offset_y = (target_h - resized.height) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


@st.cache_data(show_spinner=False)
def _extract_preview_frame(video_path: str) -> Image.Image | None:
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _draw_boundary_preview(
    frame: Image.Image,
    top_frac: float,
    bottom_frac: float,
    left_frac: float,
    right_frac: float,
) -> Image.Image:
    arr = np.array(frame.convert("RGB"))
    h, w = arr.shape[:2]

    x1 = int(w * left_frac)
    x2 = int(w * (1 - right_frac))
    y1 = int(h * top_frac)
    y2 = int(h * (1 - bottom_frac))

    overlay = arr.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    excluded = overlay.copy()
    excluded[mask == 0] = (35, 20, 20)
    preview = cv2.addWeighted(excluded, 0.65, arr, 0.35, 0)

    cv2.rectangle(preview, (x1, y1), (x2, y2), (80, 255, 120), 4)
    cv2.putText(
        preview,
        "Active court region",
        (max(20, x1 + 10), max(35, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (80, 255, 120),
        2,
    )
    return Image.fromarray(preview)


@st.cache_resource(show_spinner=False)
def _load_court_line_detector(model_path: str):
    path = Path(model_path)
    if not path.exists():
        return None
    return CourtLineDetector(str(path), device="auto")


def _draw_court_preview(frame: Image.Image, model_path: str) -> Image.Image | None:
    detector = _load_court_line_detector(model_path)
    if detector is None:
        return None
    bgr = cv2.cvtColor(np.array(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
    keypoints = detector.predict(bgr)
    preview_bgr = detector.draw(bgr, keypoints)
    preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(preview_rgb)


def _predict_court_keypoints(frame: Image.Image, model_path: str):
    detector = _load_court_line_detector(model_path)
    if detector is None:
        return None
    bgr = cv2.cvtColor(np.array(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
    return detector.predict(bgr)


def _render_court_overlay_from_points(frame: Image.Image, model_path: str, keypoints: np.ndarray):
    detector = _load_court_line_detector(model_path)
    if detector is None:
        return None
    bgr = cv2.cvtColor(np.array(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
    preview_bgr = detector.draw(bgr, np.asarray(keypoints, dtype=np.float32))
    preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(preview_rgb)


def _image_to_data_url(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _draw_keypoint_labels(image: Image.Image, keypoints: np.ndarray, selected_idx: int | None = None):
    arr = np.array(image.convert("RGB"))
    for idx, (x, y) in enumerate(np.asarray(keypoints, dtype=np.float32)):
        px, py = int(round(x)), int(round(y))
        is_selected = selected_idx == idx
        outer = (255, 255, 255)
        inner = (255, 210, 0) if not is_selected else (255, 90, 90)
        radius = 9 if is_selected else 7
        cv2.circle(arr, (px, py), radius, outer, -1, cv2.LINE_AA)
        cv2.circle(arr, (px, py), radius - 3, inner, -1, cv2.LINE_AA)
        cv2.putText(
            arr,
            str(idx),
            (px + 10, py - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            outer,
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            arr,
            str(idx),
            (px + 10, py - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    return Image.fromarray(arr)


def _inject_tennis_theme():
    st.markdown(
        """
        <style>
        :root {
            --accent-green: #2f5d50;
            --accent-green-hover: #264b40;
            --accent-green-soft: rgba(47, 93, 80, 0.16);
            --accent-border: rgba(47, 93, 80, 0.35);
            --accent-text: #f7faf8;
        }

        .stApp, .stApp p, .stApp li, .stApp label {
            color: inherit;
        }

        .stButton > button,
        .stDownloadButton > button {
            border-radius: 0.75rem;
            border: 1px solid var(--accent-border);
            background: var(--accent-green);
            color: var(--accent-text) !important;
            font-weight: 600;
            box-shadow: none;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background: var(--accent-green-hover);
            border-color: var(--accent-green-hover);
            color: var(--accent-text) !important;
        }

        .stButton > button span,
        .stDownloadButton > button span,
        .stButton > button p,
        .stDownloadButton > button p {
            color: inherit !important;
        }

        .stTextInput input:focus,
        .stNumberInput input:focus,
        .stSelectbox div[data-baseweb="select"] > div:focus-within,
        textarea:focus {
            border-color: var(--accent-green) !important;
            box-shadow: 0 0 0 1px var(--accent-green-soft) !important;
        }

        .stProgress > div > div > div > div {
            background-color: var(--accent-green);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Tennis Analysis Studio", layout="wide")
    _inject_tennis_theme()

    st.title("Tennis Analysis Studio")
    st.write(
        "Upload a tennis video, tune the main pipeline settings, and generate "
        "annotated outputs plus analytics visuals."
    )

    with st.sidebar:
        st.header("Input")
        sample_files = sorted(INPUTS_DIR.glob("*.mp4"))
        sample_names = ["None"] + [p.name for p in sample_files]
        selected_sample = st.selectbox("Use bundled sample", sample_names, index=0)
        uploaded_video = st.file_uploader(
            "Or upload a video",
            type=["mp4", "mov", "avi", "mkv"],
        )

        st.header("Pipeline")
        run_pose = st.checkbox("Enable pose estimation", value=True)
        annotate_court = st.checkbox("Annotate court lines", value=True)
        show_zones = st.checkbox("Show exclusion zones", value=False)
        device_choice = st.selectbox(
            "Compute device",
            ["CPU", "Auto GPU/CPU", "CUDA"],
            index=0,
            help="Use CPU when GPU memory is already occupied. Auto will retry on CPU if CUDA runs out of memory.",
        )
        p1_name = st.text_input("Near player name", value="P1")
        p2_name = st.text_input("Far player name", value="P2")
        skip = st.slider("Process every Nth frame", min_value=1, max_value=5, value=1)
        max_frames = st.number_input("Max frames (0 = all)", min_value=0, value=0, step=50)
        rfdetr_res = st.select_slider("RF-DETR resolution", options=[640, 960, 1280], value=960)
        vitpose_model = st.selectbox(
            "ViTPose model",
            [
                "usyd-community/vitpose-base-simple",
                "usyd-community/vitpose-base",
                "usyd-community/vitpose-large",
            ],
            index=0,
        )

        st.header("Thresholds")
        person_thr = st.slider("Person threshold", 0.1, 0.9, 0.35, 0.05)
        ball_thr = st.slider("Ball threshold", 0.1, 0.9, 0.30, 0.05)
        max_ball_diag = st.slider("Max ball diagonal fraction", 0.01, 0.10, 0.05, 0.01)
        trail_len = st.slider("Ball trail length", 5, 60, 25, 1)

        st.header("Court Mask")
        top_frac = st.slider("Top exclusion", 0.00, 0.40, 0.20, 0.01)
        bottom_frac = st.slider("Bottom exclusion", 0.00, 0.20, 0.00, 0.01)
        left_frac = st.slider("Left exclusion", 0.00, 0.25, 0.16, 0.01)
        right_frac = st.slider("Right exclusion", 0.00, 0.25, 0.18, 0.01)

        run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)

    chosen_input = None
    if uploaded_video is not None:
        chosen_input = ("upload", uploaded_video, _save_preview_upload(uploaded_video))
    elif selected_sample != "None":
        chosen_input = ("sample", None, INPUTS_DIR / selected_sample)

    court_model_path = str(APP_DIR / "models" / "keypoints_model.pth")
    adjusted_court_keypoints = None

    if chosen_input is not None:
        preview_frame = _extract_preview_frame(str(chosen_input[2]))
        with st.expander("Boundary Preview", expanded=False):
            st.caption(
                "Tune the exclusion boundaries visually. The bright rectangle is the active "
                "court region that will be used to keep player and ball detections."
            )
            if preview_frame is not None:
                st.image(
                    _draw_boundary_preview(
                        preview_frame,
                        top_frac=top_frac,
                        bottom_frac=bottom_frac,
                        left_frac=left_frac,
                        right_frac=right_frac,
                    ),
                    width="stretch",
                )
            else:
                st.warning("Could not read a preview frame from the selected video.")

        if annotate_court and preview_frame is not None:
            with st.expander("Court Line Preview", expanded=False):
                st.caption(
                    "This is the first-frame prediction from your uploaded court keypoint model. "
                    "You can fine-tune the numbered court points to correct any slightly off predictions, "
                    "and the adjusted points will be reused during full video analysis."
                )
                predicted_keypoints = _predict_court_keypoints(preview_frame, court_model_path)
                preview_id = str(chosen_input[2])
                pred_key = f"court_predicted_{preview_id}"
                adj_key = f"court_adjusted_{preview_id}"
                ver_key = f"court_points_version_{preview_id}"
                preview_draw_key = f"court_draw_preview_{preview_id}"
                if predicted_keypoints is not None:
                    if pred_key not in st.session_state:
                        st.session_state[pred_key] = predicted_keypoints.tolist()
                    if adj_key not in st.session_state:
                        st.session_state[adj_key] = predicted_keypoints.tolist()
                    if ver_key not in st.session_state:
                        st.session_state[ver_key] = 0
                    if preview_draw_key not in st.session_state:
                        st.session_state[preview_draw_key] = predicted_keypoints.tolist()

                    adjusted_points = np.asarray(st.session_state[adj_key], dtype=np.float32)
                    top_controls = st.columns([1, 1, 4])
                    with top_controls[0]:
                        if st.button("Reset all court points", key=f"reset_court_{preview_id}"):
                            st.session_state[adj_key] = st.session_state[pred_key]
                            st.session_state[ver_key] += 1
                            st.session_state[preview_draw_key] = None
                            st.rerun()
                    with top_controls[1]:
                        if st.button("Draw court lines", key=f"draw_court_{preview_id}"):
                            snapshot = np.asarray(st.session_state[adj_key], dtype=np.float32).tolist()
                            st.session_state[preview_draw_key] = snapshot
                    st.caption("Drag the yellow control points directly on the image. Release the mouse to update the points, then click `Draw court lines` to preview the adjusted court geometry.")

                    component_value = court_point_editor(
                        image_data_url=_image_to_data_url(preview_frame),
                        points=adjusted_points.tolist(),
                        width=min(1100, preview_frame.size[0]),
                        points_version=st.session_state[ver_key],
                        key=f"court_dragger_{preview_id}",
                    )
                    if component_value and len(component_value) == len(adjusted_points):
                        returned_points = np.asarray(component_value, dtype=np.float32)
                        if not np.allclose(returned_points, adjusted_points, atol=1e-2):
                            adjusted_points = returned_points
                            st.session_state[adj_key] = adjusted_points.tolist()
                            st.session_state[preview_draw_key] = None

                    adjusted_court_keypoints = np.asarray(st.session_state[adj_key], dtype=np.float32)
                    if st.session_state[preview_draw_key] is not None:
                        preview_points = np.asarray(st.session_state[preview_draw_key], dtype=np.float32)
                        try:
                            adjusted_preview = _render_court_overlay_from_points(preview_frame, court_model_path, preview_points)
                            if adjusted_preview is not None:
                                st.image(
                                    _draw_keypoint_labels(adjusted_preview, preview_points),
                                    width="stretch",
                                )
                                st.caption("Adjusted court geometry preview with numbered control points")
                            else:
                                st.warning("Preview render returned no image.")
                        except Exception as exc:
                            st.error(f"Court preview render failed: {exc}")
                    else:
                        st.info("Point positions updated. Click `Draw court lines` to render the latest court overlay preview.")
                else:
                    st.warning("Court model not found at `tennis_analysis/models/keypoints_model.pth`.")

    if run_clicked:
        if chosen_input is None:
            st.error("Choose a bundled sample or upload a video first.")
            return

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        if chosen_input[0] == "upload":
            input_path = _save_uploaded_file(chosen_input[1], run_dir)
        else:
            input_path = Path(chosen_input[2])

        progress_bar = st.progress(0.0, text="Preparing analysis...")
        status_box = st.empty()

        def on_progress(payload: dict):
            total = max(payload["total_frames"], 1)
            pct = min(payload["processed_frames"] / total, 1.0)
            progress_bar.progress(
                pct,
                text=(
                    f"Processing frame {payload['processed_frames']} / {total} "
                    f"(avg {payload['avg_ms']:.1f} ms)"
                ),
            )
            status_box.info(
                f"Current frame latency: {payload['current_ms']:.1f} ms | "
                f"Average: {payload['avg_ms']:.1f} ms"
            )

        with st.spinner("Running tennis analysis pipeline..."):
            artifacts = analyze_video(
                str(input_path),
                output_dir=str(run_dir),
                output_video_name="annotated.mp4",
                vitpose=vitpose_model,
                device={
                    "CPU": "cpu",
                    "Auto GPU/CPU": "auto",
                    "CUDA": "cuda",
                }[device_choice],
                person_thr=person_thr,
                ball_thr=ball_thr,
                run_pose=run_pose,
                annotate_court=annotate_court,
                court_model_path=court_model_path,
                court_keypoints_override=adjusted_court_keypoints.tolist() if adjusted_court_keypoints is not None else None,
                rfdetr_res=rfdetr_res,
                top_frac=top_frac,
                bottom_frac=bottom_frac,
                left_frac=left_frac,
                right_frac=right_frac,
                min_height_frac=0.0,
                max_ball_diag_frac=max_ball_diag,
                trail_len=trail_len,
                show_zones=show_zones,
                player_names={
                    "p1": p1_name.strip() or "P1",
                    "p2": p2_name.strip() or "P2",
                },
                shot_debug=False,
                skip=skip,
                max_frames=max_frames or None,
                progress_callback=on_progress,
            )

        progress_bar.progress(1.0, text="Analysis complete")
        status_box.success(f"Run complete. Outputs saved in {artifacts.output_dir}")
        st.session_state["last_run"] = artifacts

    artifacts = st.session_state.get("last_run")
    if artifacts is None:
        with st.expander("Presentation Mode", expanded=True):
            history = _presentation_history()
            if history:
                selected_idx = st.selectbox(
                    "Presentation source",
                    range(len(history)),
                    format_func=lambda idx: history[idx]["label"],
                    index=0,
                    key="presentation_history_only",
                )
                selected_source = history[selected_idx]
                presentation_data = _load_json(selected_source.get("presentation_data"))
                st.caption(f"Run directory: `{selected_source.get('run_dir')}`")
                if presentation_data:
                    tennis_presentation(
                        presentation_data,
                        height=720,
                        key=f"presentation_{selected_source.get('run_dir')}",
                    )
                else:
                    st.warning("The selected run has a presentation file, but it could not be loaded.")
            else:
                st.info("Run the pipeline once to create presentation history.")
        st.info("Run the pipeline to see annotated outputs and analytics here.")
        return

    with st.expander("Annotated Video", expanded=True):
        playable_video = artifacts.web_video or artifacts.output_video
        video_bytes = _video_bytes(playable_video)
        if video_bytes is not None:
            st.video(video_bytes)
            if artifacts.web_video is None:
                st.caption(
                    "Showing the raw OpenCV output. If playback stays blank in your browser, "
                    "install `imageio-ffmpeg` to generate a web-friendly H.264 copy."
                )
        else:
            st.warning("The annotated video file was created, but Streamlit could not load it for playback.")

    with st.expander("Summary", expanded=False):
        _render_summary(artifacts.summary)

    with st.expander("Presentation Mode", expanded=True):
        history = _presentation_history()
        source_options = []
        source_payloads = []
        latest_path = getattr(artifacts, "presentation_data", None)
        if latest_path and Path(latest_path).exists():
            source_options.append("Latest run in this session")
            source_payloads.append({
                "presentation_data": latest_path,
                "run_dir": artifacts.output_dir,
                "summary": artifacts.summary,
            })
        for run in history:
            if latest_path and Path(run["presentation_data"]) == Path(latest_path):
                continue
            source_options.append(run["label"])
            source_payloads.append(run)

        if source_options:
            selected_idx = st.selectbox(
                "Presentation source",
                range(len(source_options)),
                format_func=lambda idx: source_options[idx],
                index=0,
            )
            selected_source = source_payloads[selected_idx]
            presentation_data = _load_json(selected_source.get("presentation_data"))
            st.caption(f"Run directory: `{selected_source.get('run_dir')}`")
        else:
            presentation_data = None

        if presentation_data:
            tennis_presentation(
                presentation_data,
                height=720,
                key=f"presentation_{selected_source.get('run_dir')}",
            )
        else:
            st.info("No presentation history found yet. Run the pipeline once to create `presentation_data.json`.")

    with st.expander("Player Movement Overlay", expanded=False):
        if artifacts.overlay_image:
            st.image(artifacts.overlay_image, width="stretch")
        else:
            st.info("No player movement overlay was produced in this run.")

    with st.expander("Shot Frames", expanded=False):
        if artifacts.shot_images:
            cols = st.columns(min(3, len(artifacts.shot_images)))
            for idx, image_path in enumerate(artifacts.shot_images):
                with cols[idx % len(cols)]:
                    st.image(
                        _load_shot_card(image_path),
                        width="stretch",
                        caption=(
                            Path(image_path).stem
                            .replace("p1", p1_name.strip() or "P1")
                            .replace("p2", p2_name.strip() or "P2")
                            .replace("_", " ")
                        ),
                    )
        else:
            st.info("No shot snapshots were produced in this run.")

    with st.expander("Output Paths"):
        st.write(f"Input: `{artifacts.input_path}`")
        st.write(f"Annotated video: `{artifacts.output_video}`")
        st.write(f"Web video: `{artifacts.web_video}`")
        st.write(f"Overlay image: `{artifacts.overlay_image}`")
        st.write(f"Presentation data: `{getattr(artifacts, 'presentation_data', None)}`")
        st.write(f"Run directory: `{artifacts.output_dir}`")


if __name__ == "__main__":
    main()
