import ast
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "models" / "selected_model.joblib"
TEST_RESULTS_PATH = BASE_DIR / "outputs" / "tables" / "test_results.csv"
CV_SUMMARY_PATH = BASE_DIR / "outputs" / "tables" / "selected_cv_summary.csv"
CM_IMAGE_PATH = BASE_DIR / "outputs" / "figures" / "confusion_matrices.png"

FEATURE_COLS = [
    "SLD010H",
    "SLD020M",
    "SLQ030",
    "SLQ040",
    "SLQ080",
    "SLQ090",
    "SLQ100",
    "SLQ110",
    "SLQ120",
    "SLQ130",
]

FREQ_12M_OPTIONS = {
    "Never": 0.0,
    "Rarely (1-2 nights/week)": 1.0,
    "Occasionally (3-4 nights/week)": 2.0,
    "Frequently (5+ nights/week)": 3.0,
    "Don't know / Refused": np.nan,
}

FREQ_MONTH_OPTIONS = {
    "Never": 0.0,
    "Rarely (1 time/month)": 1.0,
    "Sometimes (2-4 times/month)": 2.0,
    "Often (5-15 times/month)": 3.0,
    "Almost always (16-30 times/month)": 4.0,
    "Don't know / Refused": np.nan,
}

FIELD_LABELS = {
    "SLD010H": "Usual sleep hours on workdays (12 means 12+)",
    "SLD020M": "Minutes to fall asleep (60 means 60+)",
    "SLQ030": "Snoring in past 12 months",
    "SLQ040": "Snorting, gasping, or stopping breathing in past 12 months",
    "SLQ080": "Trouble falling asleep in past month",
    "SLQ090": "Waking up during the night and having difficulty falling asleep again",
    "SLQ100": "Waking up too early and being unable to fall asleep again",
    "SLQ110": "Feeling unrested during the day in past month",
    "SLQ120": "Feeling overly sleepy during the day in past month",
    "SLQ130": "Not getting enough sleep in past month",
}

def build_input_row(values_dict):
    return pd.DataFrame([{col: values_dict[col] for col in FEATURE_COLS}], columns=FEATURE_COLS)

def format_value(col, val):
    if pd.isna(val):
        return "Don't know / Refused"
    if col == "SLD010H":
        return f"{int(val)} hours" if val < 12 else "12+ hours"
    if col == "SLD020M":
        return f"{int(val)} min" if val < 60 else "60+ min"
    options = FREQ_12M_OPTIONS if col in ["SLQ030", "SLQ040"] else FREQ_MONTH_OPTIONS
    for label, code in options.items():
        if pd.notna(code) and code == val:
            return label
    return str(val)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_table(path):
    return pd.read_csv(path)

PARAM_LABELS = {
    "max_depth": "Max Depth",
    "min_samples_leaf": "Minimum Samples per Leaf",
    "class_weight": "Class Weight",
    "C": "C",
    "n_neighbors": "Neighbors",
    "weights": "Weights",
}

def format_params(raw_params):
    try:
        params = ast.literal_eval(str(raw_params))
    except (ValueError, SyntaxError):
        return str(raw_params)
    if not isinstance(params, dict):
        return str(raw_params)
    ordered_keys = ["model__max_depth", "model__min_samples_leaf", "model__class_weight"]
    keys = [k for k in ordered_keys if k in params] + [k for k in params if k not in ordered_keys]
    parts = []
    for k in keys:
        short_key = k.replace("model__", "")
        label = PARAM_LABELS.get(short_key, short_key.replace("_", " ").title())
        val = params[k]
        val_text = val.capitalize() if isinstance(val, str) else str(val)
        parts.append(f"{label}: {val_text}")
    return " | ".join(parts)

def render_home(cv_df, test_df):
    st.title("Sleep Habits and Reported Sleep Disorders")
    st.write(
        "We used the NHANES 2007–08 dataset to study the relationship between sleep habits "
        "and reported sleep disorders. The model uses ten questionnaire responses to make a prediction."
    )

    st.subheader("Limitations")
    st.warning(
        "NHANES 2007-08 is an older US survey. SLQ060 asks about a diagnosis at any time "
        "in the past, while the input questions ask about recent habits or symptoms that "
        "may have changed after treatment. This app only describes patterns in that survey; "
        "it cannot establish who has a sleep disorder today or predict a future diagnosis."
    )

    best_row = cv_df.iloc[0]
    st.subheader("Selected Model")
    col1, col2, col3 = st.columns(3)
    col1.metric("Selected model", str(best_row["model"]))
    col2.metric("Mean CV Macro F1", f"{float(best_row['mean_macro_f1']):.4f}")
    col3.metric("Mean CV Recall (yes)", f"{float(best_row['mean_recall_yes']):.4f}")
    st.caption(format_params(best_row["best_params"]))

    st.subheader("Model Performance")
    st.dataframe(test_df, hide_index=True, width="stretch")

    st.subheader("5-Fold Cross-Validation Summary")
    st.dataframe(cv_df, hide_index=True, width="stretch")

    st.subheader("Held-Out Confusion Matrices")
    if CM_IMAGE_PATH.exists():
        st.image(str(CM_IMAGE_PATH), caption="Actual labels on rows, predicted labels on columns.")

def render_predict(model):
    st.title("Sleep Disorder Prediction")
    st.write(
        "Fill in the ten questionnaire items below and submit. Then change one answer "
        "and submit again to compare the previous and updated outputs side by side."
    )

    if "prev_run" not in st.session_state:
        st.session_state["prev_run"] = None
    if "curr_run" not in st.session_state:
        st.session_state["curr_run"] = None

    with st.form("sleep_form"):
        left_col, right_col = st.columns(2)

        with left_col:
            hours_val = st.number_input(
                FIELD_LABELS["SLD010H"],
                min_value=1,
                max_value=12,
                value=7,
                step=1,
            )
            hours_unknown = st.checkbox("Sleep hours: Don't know / Refused", value=False)

            mins_val = st.number_input(
                FIELD_LABELS["SLD020M"],
                min_value=0,
                max_value=60,
                value=15,
                step=1,
            )
            mins_unknown = st.checkbox("Minutes to fall asleep: Don't know / Refused", value=False)

            slq030_lbl = st.selectbox(FIELD_LABELS["SLQ030"], list(FREQ_12M_OPTIONS.keys()), index=1)
            slq040_lbl = st.selectbox(FIELD_LABELS["SLQ040"], list(FREQ_12M_OPTIONS.keys()), index=0)
            slq080_lbl = st.selectbox(FIELD_LABELS["SLQ080"], list(FREQ_MONTH_OPTIONS.keys()), index=1)

        with right_col:
            slq090_lbl = st.selectbox(FIELD_LABELS["SLQ090"], list(FREQ_MONTH_OPTIONS.keys()), index=1)
            slq100_lbl = st.selectbox(FIELD_LABELS["SLQ100"], list(FREQ_MONTH_OPTIONS.keys()), index=0)
            slq110_lbl = st.selectbox(FIELD_LABELS["SLQ110"], list(FREQ_MONTH_OPTIONS.keys()), index=1)
            slq120_lbl = st.selectbox(FIELD_LABELS["SLQ120"], list(FREQ_MONTH_OPTIONS.keys()), index=1)
            slq130_lbl = st.selectbox(FIELD_LABELS["SLQ130"], list(FREQ_MONTH_OPTIONS.keys()), index=1)

        submitted = st.form_submit_button("Predict")

    if submitted:
        values_dict = {
            "SLD010H": np.nan if hours_unknown else float(hours_val),
            "SLD020M": np.nan if mins_unknown else float(mins_val),
            "SLQ030": FREQ_12M_OPTIONS[slq030_lbl],
            "SLQ040": FREQ_12M_OPTIONS[slq040_lbl],
            "SLQ080": FREQ_MONTH_OPTIONS[slq080_lbl],
            "SLQ090": FREQ_MONTH_OPTIONS[slq090_lbl],
            "SLQ100": FREQ_MONTH_OPTIONS[slq100_lbl],
            "SLQ110": FREQ_MONTH_OPTIONS[slq110_lbl],
            "SLQ120": FREQ_MONTH_OPTIONS[slq120_lbl],
            "SLQ130": FREQ_MONTH_OPTIONS[slq130_lbl],
        }
        row_df = build_input_row(values_dict)
        pred_cls = int(model.predict(row_df)[0])
        prob_yes = float(model.predict_proba(row_df)[0, 1])

        st.session_state["prev_run"] = st.session_state["curr_run"]
        st.session_state["curr_run"] = {
            "inputs": values_dict,
            "pred": pred_cls,
            "prob_yes": prob_yes,
        }

    if st.session_state["curr_run"] is not None:
        curr = st.session_state["curr_run"]
        label_text = "Yes (1)" if curr["pred"] == 1 else "No (0)"
        st.subheader("Current Output")
        m1, m2 = st.columns(2)
        m1.metric("Predicted Response", label_text)
        m2.metric("Model score for a reported sleep disorder", f"{curr['prob_yes']:.4f}")
        st.caption(
            "This score comes from a class-weighted model trained on NHANES 2007-08 survey "
            "answers. It is not an individual's medical risk estimate or a diagnosis."
        )

        if st.session_state["prev_run"] is not None:
            prev = st.session_state["prev_run"]
            st.subheader("Comparison With Previous Submission")
            p_label = "Yes (1)" if prev["pred"] == 1 else "No (0)"
            c1, c2, c3 = st.columns(3)
            c1.metric("Previous class", p_label, f"{prev['prob_yes']:.4f} model score")
            c2.metric("Current class", label_text, f"{curr['prob_yes']:.4f} model score")
            c3.metric("Model score change", f"{curr['prob_yes'] - prev['prob_yes']:+.4f}")

            changed_rows = []
            for col in FEATURE_COLS:
                old_v = prev["inputs"][col]
                new_v = curr["inputs"][col]
                same = (pd.isna(old_v) and pd.isna(new_v)) or (pd.notna(old_v) and pd.notna(new_v) and old_v == new_v)
                if not same:
                    changed_rows.append(
                        {
                            "Field": col,
                            "Question": FIELD_LABELS[col],
                            "Previous": format_value(col, old_v),
                            "Current": format_value(col, new_v),
                        }
                    )
            if changed_rows:
                st.write("Changed answers:")
                st.dataframe(pd.DataFrame(changed_rows), hide_index=True, width="stretch")
            else:
                st.write("No input values changed between the two submissions.")

        if st.button("Clear comparison history"):
            st.session_state["prev_run"] = None
            st.session_state["curr_run"] = None
            st.rerun()

def main():
    st.set_page_config(page_title="NHANES Sleep Disorders Demo", layout="wide")
    page = st.sidebar.radio("Page", ["Home", "Predict"])
    model = load_model()
    cv_df = load_table(CV_SUMMARY_PATH)
    test_df = load_table(TEST_RESULTS_PATH)

    if page == "Home":
        render_home(cv_df, test_df)
    else:
        render_predict(model)

if __name__ == "__main__":
    main()
