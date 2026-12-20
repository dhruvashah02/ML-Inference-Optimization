
from pathlib import Path
import random
import sys

import numpy as np
import torch
import onnx
from torchvision import datasets, models, transforms

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

FP32_PATH = MODEL_DIR / "mobilenetv2_fp32.onnx"
INT8_PATH = MODEL_DIR / "mobilenetv2_int8.onnx"

IMAGE_SIZE = 224
CALIBRATION_IMAGES = 1000
RANDOM_SEED = 42

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

def make_transform():
    return transforms.Compose([
        transforms.Lambda(lambda image: image.convert("RGB")),
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


# ==========================================
# 3. CALIBRATION DATA READER
# ==========================================

class CalibrationReader(CalibrationDataReader):

    def __init__(self, image_arrays):
        self.image_arrays = image_arrays
        self.rewind()

    def get_next(self):
        try:
            image = next(self.iterator)
            return {"input": image}
        except StopIteration:
            return None

    def rewind(self):
        self.iterator = iter(self.image_arrays)


# ==========================================
# 4. EXPORT FP32 MODEL IF REQUIRED
# ==========================================

def prepare_fp32_model():

    if FP32_PATH.exists():
        print("Existing FP32 model found.")
        print("Keeping it unchanged.")
        return

    print("Exporting pretrained MobileNetV2...")

    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)
    model.eval()

    dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    torch.onnx.export(
        model,
        (dummy_input,),
        str(FP32_PATH),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    print("FP32 model exported successfully.")


# ==========================================
# 5. LOAD CALIBRATION DATA
# ==========================================

def prepare_calibration_data():

    print("\nLoading Caltech101 dataset...")

    dataset = datasets.Caltech101(
        root=str(DATA_DIR),
        target_type="category",
        transform=make_transform(),
        download=True,
    )

    print("Available images:", len(dataset))

    count = min(CALIBRATION_IMAGES, len(dataset))

    selected_indices = random.Random(RANDOM_SEED).sample(
        range(len(dataset)),
        count,
    )

    calibration_arrays = []

    for position, index in enumerate(selected_indices):

        image, _ = dataset[index]

        image_array = (
            image.unsqueeze(0)
            .numpy()
            .astype(np.float32)
        )

        calibration_arrays.append(image_array)

        if (position + 1) % 100 == 0:
            print(f"Prepared {position + 1}/{count} images")

    print("\nCalibration images prepared:", count)

    return CalibrationReader(calibration_arrays), count


# ==========================================
# 6. INT8 QUANTIZATION
# ==========================================

def quantize_model(reader):

    print("\nStarting static INT8 quantization...")

    quantize_static(
        model_input=str(FP32_PATH),
        model_output=str(INT8_PATH),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    print("INT8 quantization completed.")


# ==========================================
# 7. VERIFY MODELS
# ==========================================

def verify_models():

    if not FP32_PATH.exists():
        raise FileNotFoundError("FP32 model is missing.")

    if not INT8_PATH.exists():
        raise FileNotFoundError("INT8 model was not generated.")

    print("\nValidating ONNX models...")

    onnx.checker.check_model(str(FP32_PATH))
    onnx.checker.check_model(str(INT8_PATH))

    fp32_size = FP32_PATH.stat().st_size / (1024 * 1024)
    int8_size = INT8_PATH.stat().st_size / (1024 * 1024)

    reduction = (1 - int8_size / fp32_size) * 100

    print("\n========== MODEL RESULTS ==========")
    print(f"FP32 size: {fp32_size:.2f} MB")
    print(f"INT8 size: {int8_size:.2f} MB")
    print(f"Size reduction: {reduction:.2f}%")
    print("ONNX validation: Successful")


# ==========================================
# 8. MAIN
# ==========================================

def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("\n======================================")
    print(" ML INFERENCE BENCHMARK")
    print(" FP32 TO INT8 QUANTIZATION")
    print("======================================")

    # Do not overwrite an existing INT8 model accidentally.
    if INT8_PATH.exists():
        raise FileExistsError(
            f"\nExisting INT8 model found: {INT8_PATH}\n"
            "Back it up or rename it before running this script."
        )

    prepare_fp32_model()

    reader, count = prepare_calibration_data()

    print("\nQuantization configuration:")
    print("Calibration images:", count)
    print("Format: QDQ")
    print("Activation: QUInt8")
    print("Weight: QInt8")
    print("Per-channel: True")

    quantize_model(reader)

    verify_models()

    print("\nCalibration seed:", RANDOM_SEED)

    print("\nNext command:")
    print("python src/benchmark.py --samples 200 --runs 100")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("\nERROR:", error)
        sys.exit(1)
