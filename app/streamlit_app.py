"""Interactive local clip review."""

import base64
from pathlib import Path
from tempfile import TemporaryDirectory

import plotly.graph_objects as go
import streamlit as st

from src.inference.predictor import Predictor, Result

title = "Temporal Deepfake & Video Manipulation Detector"
st.set_page_config(page_title=title, layout="wide")
st.markdown(
    """<style>
.stApp, [data-testid="stHeader"] {background:#0b101b;color:#edf3ff}
[data-testid="stSidebar"] {background:#151f32;color:#edf3ff}
[data-testid="stMetric"] {background:#172235;padding:18px;border-radius:14px}
[data-testid="stMetricLabel"] p, [data-testid="stWidgetLabel"] p {color:#a6c8e8}
</style>""",
    unsafe_allow_html=True,
)
st.title(title)
st.caption(
    "VIDEO FORENSICS   /   Clip review     •     Scores require independent verification"
)
backend = st.sidebar.selectbox("Model backend", ["PyTorch", "ONNX"]).lower()
threshold = st.sidebar.slider("Decision threshold", 0.1, 0.9, 0.5, 0.01)
sample = st.sidebar.toggle("Load Sample Test Video")
root = Path("artifacts/smoke" if sample else "artifacts")


@st.cache_resource
def engine(folder: Path, name: str, synthetic: bool, version: int) -> Predictor:
    return Predictor(folder, name, synthetic)


def render(result: Result) -> None:
    scores = result.frame_scores
    high = result.fake_probability >= threshold
    cols = st.columns([1.5, 1, 1, 1])
    color = "#ff7589" if high else "#47e6b4"
    label = "LIKELY MANIPULATED" if high else "LIKELY AUTHENTIC"
    cols[0].markdown(
        f'<div style="border:1px solid {color};color:{color};border-radius:14px;padding:24px;font-weight:bold">{label}</div>',
        unsafe_allow_html=True,
    )
    cols[1].metric("Fake probability", f"{result.fake_probability:.1%}")
    cols[2].metric("Peak frame", f"{max(f.fake_prob for f in scores):.1%}")
    cols[3].metric("Latency", f"{result.inference_time_ms:.0f} ms")
    st.subheader("Manipulation timeline")
    fig = go.Figure(
        go.Scatter(
            x=[s.timestamp_sec for s in scores],
            y=[100 * s.fake_prob for s in scores],
            mode="lines+markers",
            line_color="#56cfff",
            customdata=[[s.frame_idx, s.attention_weight] for s in scores],
            hovertemplate="Sample %{customdata[0]} · %{x:.3f}s<br>Score %{y:.2f}%<br>Attention %{customdata[1]:.3f}<extra></extra>",
        )
    )
    fig.add_hrect(
        y0=threshold * 100, y1=100, fillcolor="#ff506a", opacity=0.13, line_width=0
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b101b",
        plot_bgcolor="#131f33",
        height=320,
        xaxis_title="Video timestamp (s)",
        yaxis_title="Frame probability (%)",
        yaxis_range=[0, 100],
        margin=dict(t=15, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)
    if not result.top_suspicious_frames:
        st.info("Select PyTorch for gradient heatmaps.")
        return
    st.subheader("Highest scoring samples")
    grid = st.columns(3)
    for i, f in enumerate(result.top_suspicious_frames):
        with grid[i % 3]:
            st.markdown(
                f"**{f.timestamp_sec:.3f} s** · Sample {f.frame_idx} · {f.fake_prob:.1%}"
            )
            left, right = st.columns(2)
            left.image(
                base64.b64decode(f.original_b64),
                caption="Face",
                use_container_width=True,
            )
            right.image(
                base64.b64decode(f.gradcam_b64),
                caption="Grad-CAM",
                use_container_width=True,
            )
    st.caption(
        "Warm colors indicate positive influence on a frame score. They do not establish where editing occurred."
    )


def main() -> None:
    if sample:
        st.warning(
            "Synthetic demo · Drawn faces, whole-frame crops and toy weights. Ignore the verdict."
        )
        path = Path("data/smoke/raw/fake/id0_clip.mp4")
        if not path.exists():
            st.info("Run python -m scripts.generate_synthetic_smoke_test --skip-mtcnn")
            return
        payload = path.read_bytes()
        suffix = ".mp4"
    else:
        upload = st.file_uploader("Choose a video", type=["mp4", "mov", "avi"])
        if not upload:
            return
        payload = upload.getvalue()
        suffix = Path(upload.name).suffix.lower()
    st.columns([1, 2, 1])[1].video(
        payload,
        format={
            ".mp4": "video/mp4",
            ".avi": "video/x-msvideo",
            ".mov": "video/quicktime",
        }[suffix],
    )
    model = root / (
        "checkpoints/best_temporal.pt"
        if backend == "pytorch"
        else "onnx/temporal_detector.onnx"
    )
    if not model.exists():
        st.error(f"Missing {model}. Train or export the selected model first.")
        return
    import hashlib

    key = (backend, sample, hashlib.sha256(payload).digest(), model.stat().st_mtime_ns)
    if st.button("Analyze video", type="primary") or (
        sample and st.session_state.get("key") != key
    ):
        try:
            with st.spinner("Analyzing clip"), TemporaryDirectory() as temp:
                video = Path(temp) / ("video" + suffix)
                video.write_bytes(payload)
                st.session_state.result = engine(
                    root, backend, sample, model.stat().st_mtime_ns
                ).analyze(video)
                st.session_state.key = key
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
            return
    if st.session_state.get("key") == key:
        render(st.session_state.result)


if __name__ == "__main__":
    main()
