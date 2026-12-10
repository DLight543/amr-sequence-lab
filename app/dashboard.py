"""Read-only Streamlit dashboard for the archived benchmark results."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.frozen_models import BINARY, DIRECT

TEAL = "#087663"
GOLD = "#b77936"


@st.cache_data
def history():
    return json.loads(Path(__file__).with_name("research_snapshot.json").read_text())


def comparison_chart(rows):
    frame = pd.DataFrame(rows)
    values = []
    for row in frame.to_dict("records"):
        for partition in ("Validation", "Test"):
            for metric, caption in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("mcc", "MCC")):
                values.append({"model": row["model"], "partition": partition, "metric": caption,
                               "value": float(row[f"{partition.lower()}_{metric}"])})
    chart = alt.Chart(pd.DataFrame(values)).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("model:N", sort=frame["model"].tolist(), title=None),
        yOffset="partition:N", x=alt.X("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("partition:N", scale=alt.Scale(domain=["Validation", "Test"], range=[GOLD, TEAL]),
                        title=None), tooltip=["model:N", "metric:N", "partition:N", alt.Tooltip("value:Q", format=".4f")]
    ).properties(width=195, height=alt.Step(30)).facet(column=alt.Column("metric:N", sort=["Accuracy", "Macro-F1", "MCC"],
                                                                         title=None))
    st.altair_chart(chart, theme=None, width="stretch")


def confusion_contents(row):
    return pd.DataFrame(row["confusion_count"], index=row["class_order"], columns=row["class_order"])


def render():
    data = history()
    split = pd.DataFrame(data["split_summary"])[["split", "records", "arg", "non_arg"]]
    for column in ("records", "arg", "non_arg"):
        split[column] = split[column].astype(int)
    split["split"] = split["split"].map({"train": "Training", "val": "Validation", "test": "Independent test"})
    st.subheader("AMR-Fold v4 benchmark")
    metrics = st.columns(3)
    for target, label, value in zip(metrics, ("Protein records", "Independent test", "Resistance categories"),
                                     (f"{split['records'].sum():,}", "5,404", "14"), strict=True):
        target.metric(label, value)
    st.dataframe(split, hide_index=True, width="stretch", column_config={"split": "Partition", "records": "Records",
                                                                         "arg": "ARG", "non_arg": "Non-ARG"})
    st.subheader("Validation versus independent test")
    st.caption("Archived results from the frozen protocol. Macro-F1 gives each category equal weight.")
    rows = data["comparison"]
    comparison_chart([r | {"model": label} for key, label in (
        (BINARY, "Dedicated binary · 0.28"), (DIRECT, "Direct 15-class · 0.16"),
    ) for r in rows if r["id"] == key])
    st.subheader("ARG detection on the independent test set")
    detections = pd.DataFrame([
        {"System": label, **{caption: data["primary"][key][metric] for metric, caption in
                            (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("mcc", "MCC"))}}
        for key, label in (("binary", "Dedicated binary XGBoost"),
                           ("collapsed", "ARG detection derived from direct 15-class XGBoost"))
    ])
    st.dataframe(detections, hide_index=True, width="stretch", column_config={
        field: st.column_config.NumberColumn(format="%.4f") for field in ("Accuracy", "Macro-F1", "MCC")
    })
    st.caption("The dedicated model learns two labels directly. The derived result groups the 14 predicted resistance "
               "categories as ARG. The chart above reports the direct model on its original 15-class task.")
    st.subheader("Fixed versus validation-selected policies")
    listed = [r for r in rows if r["id"] in {BINARY, DIRECT, "binary_xgboost_fixed",
                                            "multiclass_xgboost_argmax", "multiclass_xgboost_fixed"}]
    frame = pd.DataFrame([{"Policy": r["model"], "Task": r["task"].capitalize(),
                           "Validation macro-F1": float(r["validation_macro_f1"]),
                           "Test macro-F1": float(r["test_macro_f1"]),
                           "Test accuracy": float(r["test_accuracy"]), "Test MCC": float(r["test_mcc"])}
                          for r in listed])
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        field: st.column_config.NumberColumn(format="%.4f") for field in frame.columns[2:]
    })
    st.subheader("Confusion matrices and per-class recall")
    choice = st.radio("Test matrix", ["Dedicated binary", "Direct multiclass", "Direct collapsed to binary"], horizontal=True)
    key = {"Dedicated binary": "binary", "Direct multiclass": "direct", "Direct collapsed to binary": "collapsed"}[choice]
    st.caption("Rows are actual classes. Columns are predicted classes.")
    st.dataframe(confusion_contents(data["primary"][key]), width="stretch")
    classes = pd.DataFrame(data["primary"]["direct"]["per_class"])
    bars = alt.Chart(classes).mark_bar(color=TEAL, cornerRadiusEnd=5).encode(
        x=alt.X("recall:Q", title="Test recall", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("category:N", sort=classes["category"].tolist(), title=None),
        tooltip=["category:N", "support:Q", "correct:Q", alt.Tooltip("recall:Q", format=".3f")],
    ).properties(height=365)
    st.altair_chart(bars, theme=None, width="stretch")
    st.dataframe(classes[["category", "support", "correct", "recall", "f1"]], hide_index=True, width="stretch",
                 column_config={"recall": st.column_config.NumberColumn(format="%.3f"),
                                "f1": st.column_config.NumberColumn(format="%.3f")})
    st.subheader("Grouped 95% bootstrap intervals")
    st.caption("The original analysis resampled exact-sequence groups. All 2,000 replicates were valid.")
    intervals = pd.DataFrame([{"Task": r["task"].capitalize(), "Metric": r["metric"],
                               "Estimate": float(r["estimate"]), "Lower": float(r["lower_95"]),
                               "Upper": float(r["upper_95"]), "Valid replicates": int(r["valid_replicates"])}
                              for r in data["bootstrap"] if not r["rhs"]])
    st.dataframe(intervals, hide_index=True, width="stretch", column_config={
        field: st.column_config.NumberColumn(format="%.4f") for field in ("Estimate", "Lower", "Upper")
    })
    st.subheader("Sensitivity experiments")
    label = {"multiclass_weighted_selected": "Class-weighted XGBoost", "multiclass_dedup_selected": "Training-only sequence reduction",
             "hierarchical_forest_selected": "Random Forest gate + XGBoost", "hierarchical_xgboost_selected": "XGBoost gate + XGBoost"}
    sensitivity = pd.DataFrame([{"Model": label[key], "Test macro-F1": row["macro_f1"], "Test MCC": row["mcc"],
                                 "False ARG flags": row["false_flags"], "Missed ARGs": row["missed"]}
                                for key, row in data["sensitivity"].items()])
    st.dataframe(sensitivity, hide_index=True, width="stretch", column_config={
        field: st.column_config.NumberColumn(format="%.4f") for field in ("Test macro-F1", "Test MCC")
    })
    st.caption("Weighting and training-only reduction gave slightly higher test macro-F1 and lower MCC than the frozen direct primary. "
               "Hierarchies missed fewer ARGs and produced more false ARG flags. These comparisons leave the original primaries in place.")
    st.caption("Source: approved Phase 7C report archive and published split summary. This page reads a compact archived snapshot.")
