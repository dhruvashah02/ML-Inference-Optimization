
from pathlib import Path
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

CSV_PATH = RESULTS_DIR / "benchmark_results.csv"
JSON_PATH = RESULTS_DIR / "benchmark_summary.json"

st.set_page_config(
    page_title="ML Inference Benchmark",
    page_icon="⚡",
    layout="wide"
)


@st.cache_data
def load_results():
    if not CSV_PATH.exists() or not JSON_PATH.exists():
        raise FileNotFoundError(
            "Benchmark result files are missing from the results folder."
        )

    df = pd.read_csv(CSV_PATH)

    with open(JSON_PATH, "r", encoding="utf-8") as file:
        summary = json.load(file)

    return df, summary


st.title("⚡ ML Inference Benchmark")
st.subheader("FP32 vs INT8 Quantization Performance Analysis")

try:
    df, summary = load_results()
except Exception as error:
    st.error(str(error))
    st.stop()

quality = summary.get("quality_metrics", {})

# ---------------- OVERVIEW ----------------

st.header("1. Performance Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Model Size Reduction",
    f"{summary.get('model_size_reduction_percent', 0):.2f}%"
)

col2.metric(
    "Median Latency Speedup",
    f"{summary.get('median_latency_speedup', 0):.3f}x"
)

col3.metric(
    "FP32 Model Size",
    f"{summary.get('fp32_model_size_mb', 0):.2f} MB"
)

col4.metric(
    "INT8 Model Size",
    f"{summary.get('int8_model_size_mb', 0):.2f} MB"
)

# ---------------- LATENCY ----------------

st.header("2. Latency Comparison")

latency_columns = [
    "model",
    "mean_latency_ms",
    "median_latency_ms",
    "p95_latency_ms"
]

latency_df = df[latency_columns].set_index("model")

st.dataframe(latency_df, use_container_width=True)

st.bar_chart(
    latency_df[["median_latency_ms"]],
    y_label="Latency (milliseconds)"
)

# ---------------- THROUGHPUT ----------------

st.header("3. Throughput Comparison")

throughput_df = df[
    ["model", "throughput_images_per_sec"]
].set_index("model")

st.bar_chart(
    throughput_df,
    y_label="Images per second"
)

# ---------------- MODEL SIZE ----------------

st.header("4. Model Size Comparison")

size_df = df[
    ["model", "model_size_mb"]
].set_index("model")

st.bar_chart(
    size_df,
    y_label="Model size (MB)"
)

# ---------------- NUMERICAL QUALITY ----------------

st.header("5. Quantization Quality Analysis")

q1, q2, q3, q4 = st.columns(4)

q1.metric(
    "MAE",
    f"{quality.get('mae', 0):.4f}"
)

q2.metric(
    "RMSE",
    f"{quality.get('rmse', 0):.4f}"
)

q3.metric(
    "Maximum Absolute Error",
    f"{quality.get('maximum_absolute_error', 0):.4f}"
)

agreement = quality.get(
    "top1_prediction_agreement_percent",
    summary.get("top1_prediction_agreement_percent", 0)
)

q4.metric(
    "Top-1 Prediction Agreement",
    f"{agreement:.2f}%"
)

st.info(
    "MAE, RMSE and maximum absolute error measure differences "
    "between FP32 and INT8 model outputs. Top-1 agreement measures "
    "how often both models predict the same highest-scoring class. "
    "It is not ground-truth classification accuracy."
)

if agreement < 80:
    st.warning(
        "The top-1 prediction agreement is relatively low. "
        "INT8 changes the predicted top class for some inputs. "
        "Further model-quality evaluation would be needed before "
        "using this quantized model in a real application."
)

# ---------------- CONFIGURATION ----------------

st.header("6. Benchmark Configuration")

config = {
    "Execution Provider": summary.get("execution_provider", "Not available"),
    "Evaluation Dataset": summary.get("evaluation_dataset", "Not available"),
    "Random Seed": summary.get("random_seed", "Not available"),
    "Images Loaded": summary.get("benchmark_images_loaded", "Not available"),
    "Timed Runs per Model": summary.get("timed_runs_per_model", "Not available"),
    "Warmup Runs": summary.get("warmup_runs", "Not available"),
    "ONNX Runtime Version": summary.get("onnxruntime_version", "Not available")
}

st.json(config)

# ---------------- DOWNLOAD REPORTS ----------------

st.header("7. Download Benchmark Reports")

download_col1, download_col2 = st.columns(2)

with download_col1:
    st.download_button(
        label="Download Benchmark CSV",
        data=df.to_csv(index=False),
        file_name="benchmark_results.csv",
        mime="text/csv"
    )

with download_col2:
    st.download_button(
        label="Download Benchmark JSON Report",
        data=json.dumps(summary, indent=4),
        file_name="benchmark_summary.json",
        mime="application/json"
    )

st.divider()

st.caption(
    "ML Inference Benchmark | MobileNetV2 | ONNX Runtime | FP32 vs INT8"
)
