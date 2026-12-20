
from pathlib import Path
import argparse
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
RANDOM_SEED = 123


def make_transform():
    return transforms.Compose([
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def create_session(model_path):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def model_size_mb(path):
    return Path(path).stat().st_size / (1024 * 1024)


def get_output(session, image):
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: image})[0]


def calculate_quality_metrics(fp32_outputs, int8_outputs):

    fp32_array = np.asarray(fp32_outputs, dtype=np.float64)
    int8_array = np.asarray(int8_outputs, dtype=np.float64)

    differences = fp32_array - int8_array
    absolute_differences = np.abs(differences)

    mae = float(np.mean(absolute_differences))
    rmse = float(np.sqrt(np.mean(differences ** 2)))
    max_error = float(np.max(absolute_differences))

    fp32_predictions = np.argmax(fp32_array, axis=1)
    int8_predictions = np.argmax(int8_array, axis=1)

    agreement = float(
        np.mean(fp32_predictions == int8_predictions) * 100
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "maximum_absolute_error": max_error,
        "top1_prediction_agreement_percent": agreement,
    }


def benchmark_session(session, images, runs, warmup):

    for image in images[:warmup]:
        get_output(session, image)

    latencies = []
    predictions = []
    outputs = []

    for i in range(runs):

        image = images[i % len(images)]

        start = time.perf_counter()
        output = get_output(session, image)
        elapsed = (time.perf_counter() - start) * 1000

        latencies.append(elapsed)
        predictions.append(int(np.argmax(output[0])))

        outputs.append(output[0].astype(np.float32))

    values = np.asarray(latencies)
    total_seconds = values.sum() / 1000

    return {
        "mean_latency_ms": float(np.mean(values)),
        "median_latency_ms": float(np.median(values)),
        "p95_latency_ms": float(np.percentile(values, 95)),
        "throughput_images_per_sec": (
            float(runs / total_seconds) if total_seconds else 0
        ),
        "predictions": predictions,
        "outputs": outputs,
    }


def main():

    parser = argparse.ArgumentParser(
        description="FP32 vs INT8 inference and numerical quality analysis."
    )

    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)

    args = parser.parse_args()

    if args.samples < 1 or args.runs < 1 or args.warmup < 0:
        raise ValueError("Invalid benchmark arguments.")

    fp32_path = MODEL_DIR / "mobilenetv2_fp32.onnx"
    int8_path = MODEL_DIR / "mobilenetv2_int8.onnx"

    if not fp32_path.exists() or not int8_path.exists():
        raise FileNotFoundError("FP32 or INT8 model is missing.")

    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading Caltech101 evaluation images...")

    dataset = datasets.Caltech101(
        root=str(DATA_DIR),
        target_type="category",
        transform=make_transform(),
        download=True,
    )

    count = min(args.samples, len(dataset))

    indices = random.Random(RANDOM_SEED).sample(
        range(len(dataset)), count
    )

    images = [
        dataset[index][0].unsqueeze(0).numpy().astype(np.float32)
        for index in indices
    ]

    print(f"Loaded {count} images.")

    print("Creating ONNX Runtime sessions...")

    fp32_session = create_session(fp32_path)
    int8_session = create_session(int8_path)

    print("Benchmarking FP32...")
    fp32 = benchmark_session(
        fp32_session, images, args.runs, args.warmup
    )

    print("Benchmarking INT8...")
    int8 = benchmark_session(
        int8_session, images, args.runs, args.warmup
    )

    # Compare outputs on exactly the same timed inputs.
    quality = calculate_quality_metrics(
        fp32["outputs"],
        int8["outputs"],
    )

    fp32_size = model_size_mb(fp32_path)
    int8_size = model_size_mb(int8_path)

    size_reduction = (1 - int8_size / fp32_size) * 100

    speedup = (
        fp32["median_latency_ms"] / int8["median_latency_ms"]
    )

    rows = [
        {
            "model": "FP32",
            "model_size_mb": fp32_size,
            "mean_latency_ms": fp32["mean_latency_ms"],
            "median_latency_ms": fp32["median_latency_ms"],
            "p95_latency_ms": fp32["p95_latency_ms"],
            "throughput_images_per_sec": fp32["throughput_images_per_sec"],
        },
        {
            "model": "INT8",
            "model_size_mb": int8_size,
            "mean_latency_ms": int8["mean_latency_ms"],
            "median_latency_ms": int8["median_latency_ms"],
            "p95_latency_ms": int8["p95_latency_ms"],
            "throughput_images_per_sec": int8["throughput_images_per_sec"],
        },
    ]

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS_DIR / "benchmark_results.csv",
        index=False,
    )

    summary = {
        "execution_provider": "CPUExecutionProvider",
        "evaluation_dataset": "Caltech101",
        "random_seed": RANDOM_SEED,
        "benchmark_images_loaded": count,
        "timed_runs_per_model": args.runs,
        "warmup_runs": args.warmup,
        "fp32_model_size_mb": round(fp32_size, 4),
        "int8_model_size_mb": round(int8_size, 4),
        "model_size_reduction_percent": round(size_reduction, 2),
        "fp32_median_latency_ms": round(fp32["median_latency_ms"], 4),
        "int8_median_latency_ms": round(int8["median_latency_ms"], 4),
        "median_latency_speedup": round(speedup, 3),
        "quality_metrics": quality,
        "quality_metric_note": (
            "MAE, RMSE and maximum absolute error compare raw "
            "FP32 and INT8 outputs. Prediction agreement is not "
            "ground-truth classification accuracy."
        ),
        "onnxruntime_version": ort.__version__,
    }

    with open(
        RESULTS_DIR / "benchmark_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # Latency graph
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        ["FP32", "INT8"],
        [
            fp32["median_latency_ms"],
            int8["median_latency_ms"],
        ],
    )
    ax.set_title("Median Inference Latency")
    ax.set_ylabel("Milliseconds")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "latency_comparison.png", dpi=160)
    plt.close(fig)

    # Model size graph
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["FP32", "INT8"], [fp32_size, int8_size])
    ax.set_title("Model Size Comparison")
    ax.set_ylabel("Megabytes")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "model_size_comparison.png", dpi=160)
    plt.close(fig)

    print("\n========== BENCHMARK RESULTS ==========")
    print(df.to_string(index=False))

    print("\n========== QUANTIZATION QUALITY ==========")
    print(f"MAE: {quality['mae']:.8f}")
    print(f"RMSE: {quality['rmse']:.8f}")
    print(
        "Maximum absolute error: "
        f"{quality['maximum_absolute_error']:.8f}"
    )
    print(
        "Top-1 agreement: "
        f"{quality['top1_prediction_agreement_percent']:.2f}%"
    )

    print("\n========== PERFORMANCE ==========")
    print(f"Size reduction: {size_reduction:.2f}%")
    print(f"Median speedup: {speedup:.3f}x")

    print("\nResults saved in results/.")


if __name__ == "__main__":
    main()
