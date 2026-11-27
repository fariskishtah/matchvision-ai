"""Small, honest dashboard: video inference and separately trained event-data xG."""
import json
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st

from matchvision.config import load_config
from matchvision.pipeline import analyze_video

st.set_page_config(page_title="MatchVision AI", page_icon="⚽", layout="wide")
st.title("MatchVision AI")
st.caption("Football video estimates with explicit uncertainty")
page = st.sidebar.radio("Workspace", ["Match center", "Video analysis", "Event xG", "Student lab", "Research status"])
cfg = load_config()

if page == "Match center":
    st.info("Upload a football video in Video analysis. A/B are unlabeled jersey color groups until verified.")
    st.metric("Detector training", "Kaggle T4 pilot complete")
    st.metric("Automatic video xG", "Not validated")
elif page == "Video analysis":
    upload = st.file_uploader("Football video", type=["mp4", "mov", "mkv"])
    model_choices = ["Generic COCO baseline"]
    if Path("models/detector/best.pt").exists():
        model_choices.append("Private football pilot checkpoint")
    selected_model = st.selectbox("Detector", model_choices)
    st.write(f"Limit: {cfg['video']['max_seconds']} seconds; frames sampled every {cfg['video']['frame_stride']} frames")
    if upload and st.button("Analyze video", type="primary"):
        with st.spinner("Running real model inference and tracking"):
            with tempfile.TemporaryDirectory(prefix="matchvision-") as tmp:
                video = Path(tmp) / Path(upload.name).name
                video.write_bytes(upload.getbuffer())
                try:
                    config_path = Path("configs/finetuned.yaml") if selected_model.startswith("Private") else None
                    summary = analyze_video(video, Path(tmp) / "result", config_path)
                    timeline = pd.read_csv(Path(tmp) / "result/timeline.csv")
                    summary["source"] = upload.name
                    shares = summary["possession_share_all_frames"]
                    a, b, unknown = st.columns(3)
                    a.metric("Group A estimate", f"{shares['A']:.1%}")
                    b.metric("Group B estimate", f"{shares['B']:.1%}")
                    unknown.metric("Unknown", f"{shares['unknown']:.1%}")
                    st.caption("A/B are video-specific color or detector groups. Possession is a heuristic estimate.")
                    st.metric("Ball visible in sampled frames", f"{summary['ball_detection_rate_on_sampled_frames']:.1%}")
                    st.line_chart(timeline.set_index("time_seconds")[["ball_detected"]])
                    with st.expander("Processing details"):
                        st.json(summary)
                    st.download_button("Download timeline CSV", (Path(tmp)/"result/timeline.csv").read_bytes(),
                                       "matchvision_timeline.csv", "text/csv")
                    st.download_button("Download summary JSON", json.dumps(summary, indent=2),
                                       "matchvision_summary.json", "application/json")
                    st.download_button("Download annotated video", (Path(tmp)/"result/annotated.mp4").read_bytes(),
                                       "matchvision_annotated.mp4", "video/mp4")
                except Exception as exc:
                    st.error(str(exc))
elif page == "Event xG":
    st.info("This model uses StatsBomb shot events. It does not calculate xG from uploaded video.")
    metrics_path = Path("models/xg/xg_metrics.json")
    if metrics_path.exists():
        report = json.loads(metrics_path.read_text())
        a, b, c = st.columns(3)
        a.metric("Test shots", report["test"]["shots"])
        b.metric("Test Brier score", f'{report["test"]["brier"]:.4f}')
        c.metric("Test ROC AUC", f'{report["test"]["roc_auc"]:.3f}')
        st.json(report)
    else:
        st.warning("Event xG model metrics not present. Train with matchvision-train-xg.")
elif page == "Student lab":
    st.markdown("The editable settings are in `configs/student_config.yaml`.")
    st.table(pd.DataFrame([
        {"Setting": "education.learning_rate", "Effect": "CNN training step", "Retrain": "Yes"},
        {"Setting": "education.filters", "Effect": "CNN architecture", "Retrain": "Yes"},
        {"Setting": "detector.confidence", "Effect": "Detection filter", "Retrain": "No"},
        {"Setting": "possession.confirmation_frames", "Effect": "Possession smoothing", "Retrain": "No"},
    ]))
    st.code("python education/train_cnn_step_by_step.py --data data/jersey_crops")
else:
    st.warning("Video xG, shot detection, referee/goalkeeper labels, and validated team identities require separate evidence.")
    st.write("Event-data xG is trained separately and must not be presented as video-derived xG.")
