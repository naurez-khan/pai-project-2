"""Read-only Project 2 ML Pipeline dashboard."""
import joblib
import pandas as pd
import streamlit as st
from common import FEATURES, REPORTS, ROOT, read_json
from stage2 import predict_code_pair

st.set_page_config(page_title="Code Similarity: scikit-learn ML Pipeline", layout="wide")


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

# Custom styling: Blue (#015cbf) & Yellow (#fed600) with centered headings
st.markdown("""
<style>
    /* Hide Streamlit 3-dot hamburger menu, toolbar, and footer */
    #MainMenu {
        visibility: hidden !important;
        display: none !important;
    }
    header [data-testid="stToolbar"] {
        visibility: hidden !important;
        display: none !important;
    }
    [data-testid="stToolbar"] {
        visibility: hidden !important;
        display: none !important;
    }
    [data-testid="stDecoration"] {
        visibility: hidden !important;
        display: none !important;
    }
    footer {
        visibility: hidden !important;
        display: none !important;
    }

    /* Centered headings */
    h1, h2, h3, h4, h5, h6 {
        text-align: center !important;
    }
    .caption-text {
        text-align: center !important;
        color: #475569;
        font-size: 1.05rem;
        margin-top: -6px;
        margin-bottom: 24px;
    }

    /* Main Title Styling with Yellow Accent Bar */
    h1 {
        color: #015cbf !important;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
        padding-bottom: 12px;
        border-bottom: 4px solid #fed600;
        max-width: 900px;
        margin: 0 auto 10px auto !important;
    }

    /* Subheadings in Blue */
    h2, h3, h4 {
        color: #015cbf !important;
        font-weight: 700 !important;
        margin-top: 24px !important;
        margin-bottom: 14px !important;
    }

    /* Metric Card Styling with Blue & Yellow Accents (Flat, No Gradients) */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #fed600;
        border-left: 4px solid #015cbf;
        padding: 14px 20px;
        border-radius: 8px;
    }
    [data-testid="stMetricValue"] {
        color: #015cbf !important;
        font-weight: 800;
        font-size: 2.1rem !important;
    }
    [data-testid="stMetricLabel"] {
        color: #1e293b !important;
        font-weight: 600;
        font-size: 1rem !important;
    }

    /* Expander header styling */
    .streamlit-expanderHeader {
        background-color: #f8fafc !important;
        color: #015cbf !important;
        font-weight: 600 !important;
        border-left: 3px solid #fed600 !important;
        border-radius: 6px !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("Code Similarity: scikit-learn ML Pipeline")
st.markdown(
    '<p class="caption-text">Leakage-free pair splitting, cross-validated hyperparameter tuning, and held-out test evaluation</p>',
    unsafe_allow_html=True,
)

if not (REPORTS / "test_metrics.json").exists():
    st.info("Run Stages 08-10 from the README to train and evaluate the ML pipeline.")
else:
    test_metrics = read_json(REPORTS / "test_metrics.json")
    best_params = read_json(REPORTS / "best_params.json") if (REPORTS / "best_params.json").exists() else {}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Held-Out ROC-AUC", f"{test_metrics['roc_auc']:.4f}")
    m2.metric("Held-Out F1", f"{test_metrics['f1']:.4f}")
    m3.metric("Held-Out Accuracy", f"{test_metrics['accuracy']:.4f}")
    m4.metric("Winning Model", best_params.get("winning_model", "Pipeline"))

    st.divider()
    st.subheader("Compare Two Python Solutions (Live ML Prediction)")
    model_path = ROOT / "models" / "code_similarity_pipeline.joblib"
    if not model_path.exists():
        st.info("Run Stage 09 (`pipeline/09_train_and_tune.py`) to train and save the ML pipeline model.")
    else:
        model = load_model(str(model_path))
        input_method = st.radio("Input method:", ["Paste Code", "Upload .py Files"], horizontal=True)

        code_a, code_b = "", ""
        col_a, col_b = st.columns(2)

        if input_method == "Paste Code":
            default_a = (
                "def sum_even(nums):\n"
                "    total = 0\n"
                "    for x in nums:\n"
                "        if x % 2 == 0:\n"
                "            total += x\n"
                "    return total\n"
            )
            default_b = (
                "def count_even_sum(arr):\n"
                "    ans = 0\n"
                "    for val in arr:\n"
                "        if val % 2 == 0:\n"
                "            ans += val\n"
                "    return ans\n"
            )
            with col_a:
                code_a = st.text_area("Code A (Python):", value=default_a, height=200)
            with col_b:
                code_b = st.text_area("Code B (Python):", value=default_b, height=200)
        else:
            with col_a:
                file_a = st.file_uploader("Upload Code A (.py)", type=["py", "txt"], key="file_a")
                if file_a is not None:
                    code_a = file_a.getvalue().decode("utf-8", errors="replace")
            with col_b:
                file_b = st.file_uploader("Upload Code B (.py)", type=["py", "txt"], key="file_b")
                if file_b is not None:
                    code_b = file_b.getvalue().decode("utf-8", errors="replace")

        if st.button("Check Similarity", type="primary"):
            if not code_a.strip() or not code_b.strip():
                st.warning("Please provide both Code A and Code B.")
            else:
                try:
                    result = predict_code_pair(model, code_a, code_b)
                    prob = result["probability"]
                    if result["same_problem"]:
                        st.success(
                            f"Prediction: Same Problem (Label 1) — Confidence: {prob:.1%}"
                        )
                    else:
                        st.error(
                            f"Prediction: Different Problem (Label 0) — Same-Problem Probability: {prob:.1%}"
                        )
                    feat_df = pd.DataFrame(
                        [{k: f"{result['features'][k]:.4f}" for k in FEATURES}]
                    )
                    st.dataframe(feat_df, hide_index=True, use_container_width=True)
                except SyntaxError as exc:
                    st.error(f"Invalid Python syntax detected (Line {exc.lineno}: {exc.msg}).")
                except Exception as exc:
                    st.error(f"Could not analyze code pair: {exc}")

    st.write("")
    if (REPORTS / "ml_evaluation.png").exists():
        st.image(str(REPORTS / "ml_evaluation.png"), caption="Held-Out Test Evaluation", use_container_width=True)

    if (REPORTS / "cv_results.csv").exists():
        with st.expander("Cross-Validation Leaderboard"):
            cv_df = pd.read_csv(REPORTS / "cv_results.csv")
            st.dataframe(cv_df, hide_index=True, use_container_width=True)

    if best_params:
        with st.expander("Best Pipeline Parameters & Split Summary"):
            st.json(best_params)
            if (REPORTS / "split_summary.json").exists():
                st.json(read_json(REPORTS / "split_summary.json"))

    with st.expander("Held-Out Test Metrics"):
        st.json(test_metrics)

    if (REPORTS / "model_evaluation.md").exists():
        st.markdown((REPORTS / "model_evaluation.md").read_text(encoding="utf-8"))
