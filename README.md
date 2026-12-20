
# ML Inference Optimization: FP32 vs INT8 Quantization

An end-to-end machine learning model optimization project that evaluates the performance of FP32 and INT8 quantized MobileNetV2 models using ONNX Runtime.

The project investigates the trade-off between model compression, inference speed, and numerical output differences. An interactive Streamlit dashboard presents the benchmark results.

## 1. Project Objectives

- Export pretrained MobileNetV2 from PyTorch to ONNX.
- Apply static INT8 quantization using calibration data.
- Compare FP32 and INT8 inference performance.
- Measure model size, latency, and throughput.
- Analyze numerical differences between model outputs.
- Visualize benchmark results through Streamlit.

## 2. System Architecture

```mermaid
flowchart TD
    A["Pretrained MobileNetV2"] --> B["ONNX FP32 Export"]
    B --> C["FP32 ONNX Model"]
    C --> D["Static INT8 Quantization"]
    D --> E["INT8 ONNX Model"]

    F["Caltech101 Dataset"] --> G["Image Preprocessing"]
    G --> H["Inference Benchmark"]

    C --> H
    E --> H

    H --> I["Performance and Quality Analysis"]
    I --> J["CSV and JSON Reports"]
    J --> K["Streamlit Dashboard"]
```

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| PyTorch | Pretrained deep learning model |
| Torchvision | Dataset and image preprocessing |
| ONNX | Model interchange format |
| ONNX Runtime | Model inference |
| NumPy | Numerical calculations |
| Pandas | Benchmark data processing |
| Matplotlib | Visualization |
| Streamlit | Interactive dashboard |

## 4. Project Structure

```text
ML-Inference-Optimization/
|
|-- data/
|
|-- models/
|   |-- mobilenetv2_fp32.onnx
|   |-- mobilenetv2_int8.onnx
|
|-- results/
|   |-- benchmark_results.csv
|   |-- benchmark_summary.json
|   |-- latency_comparison.png
|   |-- model_size_comparison.png
|
|-- src/
|   |-- prepare_models.py
|   |-- benchmark.py
|   |-- dashboard.py
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## 5. Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Visual Studio Code
- Windows 10/11

### Clone the repository

```powershell
git clone YOUR_GITHUB_REPOSITORY_URL
cd ML-Inference-Optimization
```

### Create a virtual environment

```powershell
python -m venv .venv
```

### Activate the environment

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## 6. Running the Project

Run commands from the project root.

### Prepare and quantize models

```powershell
python src/prepare_models.py
```

This script exports MobileNetV2 into ONNX format and generates the static INT8 quantized model using calibration images.

Note: Model generation downloads pretrained weights and the calibration dataset if they are not already available.

### Run the benchmark

```powershell
python src/benchmark.py --samples 200 --runs 100
```

The benchmark evaluates both models using the same input images and records performance and numerical quality metrics.

### Launch the dashboard

```powershell
python -m streamlit run src/dashboard.py
```

Open:

http://localhost:8501

## 7. Benchmark Configuration

| Parameter | Value |
|---|---|
| Model | MobileNetV2 |
| Evaluation dataset | Caltech101 |
| Images loaded | 200 |
| Timed runs per model | 100 |
| Warmup runs | 10 |
| Execution provider | CPUExecutionProvider |
| ONNX Runtime version | 1.32.0 |
| Random seed | 123 |

## 8. Benchmark Results

### Model Performance

| Metric | FP32 | INT8 |
|---|---:|---:|
| Model size | 13.34 MB | 3.72 MB |

### Optimization Results

| Metric | Result |
|---|---:|
| Model size reduction | 72.09% |
| Median latency speedup | 1.226x |
| MAE | 0.3612 |
| RMSE | 0.5062 |
| Maximum absolute error | 5.5232 |
| Top-1 prediction agreement | 50.00% |

### Result Interpretation

**Model compression:** INT8 quantization reduced model storage from 13.34 MB to 3.72 MB, representing a 72.09% reduction.

**Inference speed:** The INT8 model achieved a measured median latency speedup of 1.226x compared with FP32.

**Numerical differences:** MAE, RMSE, and maximum absolute error quantify differences between the output tensors of the FP32 and INT8 models.

**Prediction agreement:** Both models produced the same highest-scoring class for 50% of the evaluated images.

These results demonstrate that model compression and inference performance should be evaluated alongside prediction quality.

## 9. Evaluation Metrics

| Metric | Explanation |
|---|---|
| Model Size | Storage required by the ONNX model |
| Latency | Time required to process an input |
| Throughput | Number of images processed per second |
| MAE | Mean absolute difference between model outputs |
| RMSE | Root mean squared difference between model outputs |
| Maximum Absolute Error | Largest absolute difference between outputs |
| Top-1 Agreement | Percentage of inputs where both models select the same highest-scoring class |

Important: Top-1 prediction agreement is not classification accuracy. It does not measure how often predictions match ground-truth labels.

## 10. Limitations

- Evaluation uses 200 images from Caltech101.
- Only CPU inference was benchmarked.
- INT8 quantization changes the numerical outputs of the original model.
- Top-1 prediction agreement is 50%, indicating substantial differences in predicted classes.
- Caltech101 category labels are not directly equivalent to MobileNetV2's 1,000 ImageNet output classes.
- Ground-truth ImageNet classification accuracy has not been established.
- Results may vary with hardware, CPU load, and execution environment.

## 11. Future Improvements

- Evaluate on a larger validation dataset.
- Measure ground-truth classification accuracy using correctly mapped ImageNet labels.
- Investigate alternative quantization configurations and quantization-aware training.
- Compare CPU and GPU inference.
- Evaluate additional pretrained architectures.
- Explore ONNX Runtime performance optimizations.

## 12. Conclusion

This project demonstrates the practical application of static INT8 quantization for optimizing deep learning inference.

The benchmark achieved a 72.09% reduction in model size and a 1.226x median latency speedup.

However, the 50% top-1 prediction agreement indicates that prediction quality requires further investigation. The results highlight why model optimization should consider storage, speed, and output quality together.

The project combines model export, quantization, inference benchmarking, numerical analysis, and interactive visualization into an end-to-end ML optimization workflow.
