"""FraudLens — Streamlit app. Run from the repository root: ``streamlit run app/app.py``."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402
import views  # noqa: E402

from fraudlens import config  # noqa: E402
from fraudlens.appdata import discover_artifact_roots, load_artifact_set, validate_upload  # noqa: E402
from fraudlens.data import DataValidationError, read_csv  # noqa: E402

st.set_page_config(page_title="FraudLens", page_icon="🔎", layout="wide")


@st.cache_data(show_spinner=False, max_entries=2)
def _parse_upload(data: bytes, name: str):
    import io

    try:
        return validate_upload(name, read_csv(io.BytesIO(data))), None
    except DataValidationError as exc:
        return None, exc.problems


@st.cache_resource(show_spinner="Loading model…")
def _load(root: str, mtime: float, allow_mismatch: bool):  # mtime busts the cache when the model is re-trained
    return load_artifact_set(root, allow_version_mismatch=allow_mismatch)


def _onboarding() -> None:
    st.title("FraudLens")
    st.subheader("Explainable Fraud Detection & Risk Analysis")
    st.info("No trained model found yet. FraudLens does not ship a model: you train one locally.")
    st.markdown(
        "**With the real dataset** (see `docs/DATA_CARD.md` to obtain `creditcard.csv`, place it in `data/raw/`):"
    )
    st.code("python -m fraudlens train", language="bash")
    st.markdown("**Quick demo with synthetic data** (not real fraud data — for trying the app only):")
    st.code("python -m fraudlens train --synthetic", language="bash")
    st.markdown("Then reload this page.")


def main() -> None:
    roots = discover_artifact_roots()
    st.sidebar.title("🔎 FraudLens")
    st.sidebar.caption("Detect suspicious transactions. Understand the trade-offs.")
    if not roots:
        _onboarding()
        return
    label = st.sidebar.selectbox("Model artifacts", list(roots)) if len(roots) > 1 else next(iter(roots))
    if len(roots) == 1:
        st.sidebar.caption(f"Artifacts: {label}")
    root = roots[label]
    allow = st.sidebar.toggle("Allow library-version mismatch (unsafe)", value=False,
                              help="Pickled models are not guaranteed portable across scikit-learn versions.")
    meta_file = config.ArtifactPaths(root).model_dir / "model_metadata.json"
    aset = _load(str(root), meta_file.stat().st_mtime, allow)

    # the active threshold follows the artifact set unless the user moves it
    if st.session_state.get("_root") != str(root):
        st.session_state["_root"] = str(root)
        st.session_state["threshold"] = aset.recommended_threshold()
    st.sidebar.slider("Active decision threshold", 0.0, 1.0, step=0.005, key="threshold")
    st.sidebar.button("Reset to recommended", on_click=lambda: st.session_state.update(threshold=aset.recommended_threshold()))
    st.sidebar.caption(f"Recommended (validation, max F1): {aset.recommended_threshold():.3f}")

    up_file = st.sidebar.file_uploader("Transactions CSV", type="csv",
                                       help="Processed in memory only. Do not upload real cardholder data.")
    upload = None
    if up_file is not None:
        upload, problems = _parse_upload(up_file.getvalue(), up_file.name)
        if problems:
            st.sidebar.error("Cannot read this file:\n\n" + "\n".join(f"- {p}" for p in problems))
        elif not upload.validation.ok:
            st.sidebar.error("This file does not match the schema (details in *Fraud Risk Scoring*).")
        else:
            st.sidebar.success(f"{len(upload.frame):,} rows · {'labelled' if upload.validation.has_target else 'unlabelled'}")

    section = st.sidebar.radio("Section", views.SECTIONS)
    if aset.error and aset.model is None:
        st.error(f"The model could not be loaded: {aset.error}")
        if aset.metadata is None:
            return
    ctx = views.Ctx(aset=aset, upload=upload, threshold=float(st.session_state["threshold"]))
    {
        "Dashboard": views.dashboard, "Data Explorer": views.data_explorer, "Model Comparison": views.model_comparison,
        "Fraud Risk Scoring": views.scoring, "Threshold Analysis": views.threshold_analysis,
        "Error Analysis": views.error_analysis, "Probability Calibration": views.calibration,
        "Cost Simulation": views.cost_simulation, "Export": views.export, "About / Model Card": views.about,
    }[section](ctx)


main()
