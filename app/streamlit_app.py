"""Local educational interface for two frozen protein sequence classifiers."""

import hashlib
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.batch import export_csv, process_batch
from app import dashboard
from app.frozen_models import BINARY, DIRECT, load_models
from app.prediction import predict_one, predict, sparse_features
from app.protein_input import InvalidInput, MAX_UPLOAD, prepare, read_single

APP = Path(__file__).resolve().parent
TRAINING_EXAMPLE = APP / "demo/training-arg.fasta"
PAGES = ("Home", "Single protein", "Batch prediction", "Model comparison", "Research results", "Methodology & about")
RESEARCH_ONLY = "Research and education only. This prototype has no clinical validation."


@st.cache_resource
def startup_models():
    return load_models()


def heading(title, description):
    # The supplied text is static UI copy, with no interpolated user input.
    st.html(f'<div class="page-head"><h1>{title}</h1><p>{description}</p></div>')


def go(page):
    st.session_state.navigation = page


def home():
    st.html("""
      <section class="hero">
        <div class="eyebrow">Protein sequence analysis</div>
        <h1>Explore antimicrobial resistance predictions.</h1>
        <p>Analyze an amino-acid sequence with a frozen research model and examine the scores behind its prediction.</p>
      </section>
    """)
    start, browse, _ = st.columns([1.15, 1.1, 1.9])
    start.button("Analyze a protein", type="primary", on_click=go, args=("Single protein",), width="stretch")
    browse.button("View research results", on_click=go, args=("Research results",), width="stretch")
    cols = st.columns(3)
    for col, label, value in zip(cols, ("AMR-Fold v4 records", "Sequence features", "Output categories"),
                                 ("54,044", "8,000", "15"), strict=True):
        col.metric(label, value)
    st.subheader("About the research")
    st.markdown("**Machine Learning Prediction of Antimicrobial Resistance from Bacterial Protein Sequences**")
    context, approach = st.columns(2, gap="large")
    with context:
        st.markdown("**Why it matters**")
        st.write("Antimicrobial resistance occurs when microorganisms stop responding to drugs designed to treat them. "
                 "Studying resistance supports UN Sustainable Development Goal 3 on health and well-being.")
    with approach:
        st.markdown("**What the study tested**")
        st.write("The project compared Logistic Regression, Random Forest and XGBoost on AMR-Fold v4 using overlapping "
                 "protein triplets. The app demonstrates the two XGBoost systems chosen before the independent test.")
    st.caption(RESEARCH_ONLY)


def sequence_controls(prefix):
    text_key = f"{prefix}_text"
    training_text = TRAINING_EXAMPLE.read_text() if TRAINING_EXAMPLE.is_file() else None
    synthetic, training = st.columns(2)
    synthetic.button("Load synthetic example", key=f"{prefix}_example", width="stretch",
                     on_click=lambda: st.session_state.update({text_key: (APP / "demo/synthetic-single.fasta").read_text()}))
    if training_text is not None:
        training.button("Load training ARG example", key=f"{prefix}_training", width="stretch",
                        on_click=lambda: st.session_state.update({text_key: training_text}))
    value = st.text_area("Protein sequence or single FASTA record", height=145, key=text_key,
                         max_chars=MAX_UPLOAD, placeholder="Paste amino-acid letters, or a FASTA record beginning with >.")
    st.caption("Accepts lowercase and line breaks. Nonstandard residues stay in place and interrupt 3-mer windows.")
    if training_text is not None and value.strip() == training_text.strip():
        st.info("Training-set demonstration • Seq_12226 · AMR-Fold v4 annotation: bacitracin (ARG). "
                "This example illustrates the interface and does not provide independent evaluation evidence.")
    return value


def window_metrics(protein):
    columns = st.columns(4)
    for column, label, value in zip(columns, ("Protein length", "Possible windows", "Valid windows", "Skipped windows"),
                                     (protein.encoded.length, protein.encoded.possible, protein.encoded.valid,
                                      protein.encoded.skipped), strict=True):
        column.metric(label, f"{value:,}")


def category_scores(result):
    frame = pd.DataFrame([{"Category": key, "Score": score} for key, score in result.scores.items()])
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Category:N", sort="-x", title=None),
        x=alt.X("Score:Q", title="Uncalibrated class score", scale=alt.Scale(domain=[0, 1])),
        color=alt.condition(alt.datum.Category == "non_ARG", alt.value("#77928a"), alt.value("#087663")),
        tooltip=["Category:N", alt.Tooltip("Score:Q", format=".6f")],
    ).properties(height=345)
    st.altair_chart(bars, theme=None, width="stretch")
    with st.expander("All 15 class scores"):
        st.dataframe(frame, hide_index=True, width="stretch",
                     column_config={"Score": st.column_config.NumberColumn(format="%.6f")})


def fingerprint(value):
    return hashlib.sha256(value.encode("utf-8")).digest()


def single(models):
    heading("Single protein prediction", "Score one protein with the frozen 15-class XGBoost model.")
    value = sequence_controls("single")
    if st.button("Analyze protein", key="single_submit", type="primary"):
        st.session_state.pop("single_result", None)
        try:
            protein = prepare(read_single(value))
            outcome, elapsed = predict_one(models[DIRECT], protein)
        except InvalidInput as error:
            st.error(str(error))
        else:
            st.session_state.single_result = (fingerprint(value), protein, outcome, elapsed)
    saved = st.session_state.get("single_result")
    if saved and saved[0] == fingerprint(value):
        _, protein, outcome, elapsed = saved
        st.subheader("Prediction result")
        metrics = st.columns(4)
        for column, label, score in zip(metrics, ("Predicted status", "Combined ARG score", "Frozen threshold", "Prediction time"),
                                         (outcome.status, f"{outcome.arg_score:.4f}", f"{outcome.threshold:.2f}",
                                          f"{elapsed * 1000:.2f} ms"), strict=True):
            column.metric(label, score)
        if outcome.category is not None:
            st.write(f"Predicted resistance category: **{outcome.category}**")
        window_metrics(protein)
        for warning in protein.warnings:
            st.warning(warning)
        st.subheader("Category scores")
        category_scores(outcome)
        st.caption("The combined ARG score sums the 14 resistance-category scores. Scores are uncalibrated.")


def batch(models):
    heading("Batch FASTA prediction", "Score multiple proteins and download one row per FASTA record.")
    uploaded = st.file_uploader("Upload a protein FASTA file — 256 KiB maximum", type=["fasta", "faa", "fa", "txt"],
                                max_upload_size=1)
    st.caption("Streamlit shows its 1 MB transport limit. This app processes at most 256 KiB (262,144 bytes), "
               "with up to 100 unique FASTA records and 10,000 residues per record. Invalid records are listed as rejected.")
    oversized = uploaded is not None and uploaded.size > MAX_UPLOAD
    if oversized:
        st.error("This upload exceeds the app’s 256 KiB limit. Choose a smaller FASTA file.")
    chosen = None
    controls = st.columns([1, 1.08, 2])
    if controls[0].button("Analyze uploaded FASTA", type="primary", disabled=uploaded is None or oversized):
        chosen = ("upload", uploaded.getvalue())
    if controls[1].button("Run synthetic batch"):
        chosen = ("synthetic", (APP / "demo/synthetic-batch.fasta").read_bytes())
    upload_key = (uploaded.name, uploaded.file_id) if uploaded is not None else None
    if chosen:
        st.session_state.pop("batch_result", None)
        try:
            rows = process_batch(chosen[1], models[DIRECT])
        except InvalidInput as error:
            st.error(str(error))
        else:
            st.session_state.batch_result = (chosen[0], upload_key, rows)
    result = st.session_state.get("batch_result")
    if result and result[1] == upload_key:
        source, _, rows = result
        scored = sum(row["processing_status"] == "Scored" for row in rows)
        st.subheader("Batch results")
        st.write(f"{scored} of {len(rows)} records scored · {'synthetic demonstration' if source == 'synthetic' else 'uploaded FASTA'}")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "sequence_id": "Sequence ID", "length": "Length", "status": "Predicted status", "category": "Predicted category",
            "arg_score": st.column_config.NumberColumn("Combined ARG score", format="%.4f"),
            "input_quality": "Input quality", "processing_status": "Processing status",
        })
        st.download_button("Download CSV", export_csv(rows), "amr-predictions.csv", "text/csv", type="primary")
        st.caption("Rejected records appear in the export without a prediction score.")


def compare(models):
    heading("Compare the frozen models", "Score the same protein with both approved XGBoost systems.")
    value = sequence_controls("compare")
    if st.button("Compare predictions", key="compare_submit", type="primary"):
        st.session_state.pop("compare_result", None)
        try:
            protein = prepare(read_single(value))
            matrix = sparse_features([protein])
            predictions = [predict(models[key], matrix)[0] for key in (DIRECT, BINARY)]
        except InvalidInput as error:
            st.error(str(error))
        else:
            st.session_state.compare_result = (fingerprint(value), protein, predictions)
    result = st.session_state.get("compare_result")
    if result and result[0] == fingerprint(value):
        _, protein, predictions = result
        columns = st.columns(2, gap="large")
        for column, label, outcome in zip(columns, ("Direct 15-class XGBoost · primary", "Dedicated binary XGBoost"),
                                           predictions, strict=True):
            with column:
                st.subheader(label)
                st.metric("Predicted status", outcome.status)
                st.write(f"ARG score **{outcome.arg_score:.4f}** · frozen threshold **{outcome.threshold:.2f}**")
                if outcome.category:
                    st.write(f"Predicted resistance category: **{outcome.category}**")
        for warning in protein.warnings:
            st.warning(warning)
    st.write("The 15-class model learns resistance categories and sums their scores to detect ARG. "
             "The binary model learns ARG versus non-ARG directly. Different objectives and frozen thresholds can produce different predictions.")
    st.caption("Compare the systems on the same sequence. The numerical scores are uncalibrated.")


def methodology():
    heading("Methodology & about", "How a protein sequence becomes a model prediction.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("From sequence to features")
        st.markdown("""
- **Protein sequence.** An ordered chain of amino acids represented here by letters.
- **3-mer encoding.** Move a three-residue window one position at a time. For example, ACDE yields ACD and CDE. Each count is divided by the full protein length.
- **Nonstandard residues.** B, J, O, U, X and Z remain in the sequence. Any window containing one is skipped.
- **Sparse matrix.** The model has 8,000 possible triplet columns. Storing only the nonzero entries limits memory use.
        """)
    with c2:
        st.subheader("From features to scores")
        st.markdown("""
- **Logistic Regression** combines feature values linearly and converts them to class scores.
- **Random Forest** combines many independent trees.
- **XGBoost** adds trees in stages to improve the model objective.
- **Frozen decisions.** The direct model sums the 14 ARG scores and uses a strict 0.16 threshold. The comparison model applies a strict 0.28 threshold to its binary ARG score. Exact ties are non-ARG.
        """)
    st.subheader("Benchmark limitations")
    st.write("Triplet frequencies lose the overall order of a protein. Rare categories have limited benchmark support, "
             "and exact sequence recurrence does not establish biological independence. Curated frequencies cannot estimate real-world prevalence. "
             "Outputs for unfamiliar inputs may be unreliable.")
    st.subheader("References")
    st.markdown("[AMR-Fold v4 on Zenodo](https://doi.org/10.5281/zenodo.21158798) · "
                "[WHO on antimicrobial resistance](https://www.who.int/news-room/fact-sheets/detail/antimicrobial-resistance) · "
                "[XGBoost research paper](https://arxiv.org/abs/1603.02754) · "
                "[UN SDG 3](https://sdgs.un.org/goals/goal3)")


def main():
    st.set_page_config(page_title="AMR Sequence Lab", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")
    st.html(f"<style>{(APP / 'style.css').read_text()}</style>")
    with st.sidebar:
        st.html('<div class="brand"><span class="brand-mark">AMR</span>Sequence Lab</div>')
        page = st.radio("Navigation", PAGES, key="navigation", label_visibility="collapsed")
        st.divider()
        st.caption(RESEARCH_ONLY)
        st.caption("A hosted copy processes submissions remotely. Use only public or non-sensitive sequences.")
    try:
        models = startup_models()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Frozen model startup verification failed. {error}")
        st.stop()
    if page == "Home":
        home()
    elif page == "Single protein":
        single(models)
    elif page == "Batch prediction":
        batch(models)
    elif page == "Model comparison":
        compare(models)
    elif page == "Research results":
        heading("Research results", "Validation and independent test results from the completed study.")
        dashboard.render()
    else:
        methodology()


if __name__ == "__main__":
    main()
