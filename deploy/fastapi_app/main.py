#!/usr/bin/env python3
"""
main.py — FastAPI inference service for SegFormer segmentation.

Endpoints:
  GET  /health            — Health check
  GET  /info              — Model info
  POST /predict           — Single image segmentation, returns mask
  POST /overlay           — Single image, returns overlaid RGB image
  POST /batch             — Batch inference

Usage:
  uvicorn deploy.fastapi_app.main:app --host 0.0.0.0 --port 6006 --workers 4

Environment variables:
  MODEL_TYPE=pytorch|onnx    (default: onnx if .onnx exists, else pytorch)
  MODEL_PATH=path/to/model    (overrides default paths)
"""

import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image

# ── project root ──────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# ── config ────────────────────────────────────────────────────
IMG_SIZE = (720, 1280)          # H × W
NUM_CLASSES = 7
DEFAULT_PT_PATH = ROOT / "checkpoints" / "checkpoint_best.pt"
DEFAULT_ONNX_PATH = ROOT / "checkpoints" / "model.onnx"
CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "vegetation", "background"
]
# BDD100K palette: [R, G, B] per class
PALETTE = np.array([
    [128, 64, 128],   # road — purple
    [244, 35, 232],   # sidewalk — magenta
    [102, 102, 156],   # building — grey-purple
    [190, 153, 153],   # wall — light grey
    [153, 153, 153],   # fence — grey
    [107, 142, 35],    # vegetation — green
    [0, 0, 0],         # background — black
], dtype=np.uint8)

# ── model loading ─────────────────────────────────────────────
model = None
model_type = None
torch_model = None


def load_model():
    """Load PyTorch, ONNX or TRT engine."""
    global model, model_type, torch_model

    model_path = os.environ.get("MODEL_PATH")
    preferred_type = os.environ.get("MODEL_TYPE", "").lower()

    onnx_path = Path(model_path) if model_path else DEFAULT_ONNX_PATH
    pt_path = Path(model_path) if model_path else DEFAULT_PT_PATH

    # 确定使用哪个模型
    if preferred_type == "pytorch" and pt_path.exists():
        model_type = "pytorch"
        model_path = pt_path
    elif preferred_type == "onnx" and onnx_path.exists():
        model_type = "onnx"
        model_path = onnx_path
    elif onnx_path.exists():
        model_type = "onnx"
        model_path = onnx_path
    elif pt_path.exists():
        model_type = "pytorch"
        model_path = pt_path
    else:
        raise FileNotFoundError(
            f"No model found. Checked: {onnx_path}, {pt_path}"
        )

    print(f"[FastAPI] 使用模型: {model_path} (类型: {model_type})")

    if model_type == "onnx":
        try:
            import onnxruntime as ort
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            model = ort.InferenceSession(str(model_path), sess_options, providers=providers)
            print(f"[FastAPI] ONNX 模型已加载: {model_path}")
        except ImportError:
            raise ImportError("onnxruntime 未安装，运行: pip install onnxruntime-gpu")
        except Exception as e:
            raise RuntimeError(f"ONNX 模型加载失败: {e}")

    else:  # PyTorch
        from src.train import build_model

        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})

        torch_model = build_model(
            num_classes=NUM_CLASSES,
            compile_model=False,
            encoder_weights=cfg.get("encoder_weights"),
            encoder_weights_path=Path(cfg["encoder_weights_path"]) if cfg.get("encoder_weights_path") else None,
        )
        torch_model.load_state_dict(ckpt["model_state_dict"])
        torch_model.eval()
        print(f"[FastAPI] PyTorch 模型已加载: {model_path}")


def _preprocess(img: Image.Image) -> np.ndarray:
    """Resize + normalize image to [0, 1] float array [1×3×H×W]."""
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE[1], IMG_SIZE[0]), Image.BILINEAR)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return arr[np.newaxis, ...]


def _postprocess(logits: np.ndarray) -> np.ndarray:
    """Argmax → palette-coloured mask [H×W×3]."""
    pred = np.argmax(logits, axis=1)[0]
    return PALETTE[pred]


def _run_inference(tensor: np.ndarray) -> np.ndarray:
    """统一推理接口。"""
    if model_type == "onnx":
        input_name = model.get_inputs()[0].name
        logits = model.run(None, {input_name: tensor.astype(np.float32)})[0]
    else:
        with torch.no_grad():
            img_tensor = torch.from_numpy(tensor)
            output = torch_model(img_tensor)
            if isinstance(output, (tuple, list)):
                output = output[-1]
            logits = output.numpy()
    return logits


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="SegFormer BDD100K Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


# ── endpoints ──────────────────────────────────────────────────
@app.get("/")
def root():
    """根路径：浏览器直接打开端口时不再 404。"""
    return {
        "service": "SegFormer BDD100K Inference API",
        "docs": "/docs",
        "health": "/health",
        "info": "/info",
        "hint": "POST /predict、/overlay、/batch 需上传图片，请用 /docs 试调",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "model_type": model_type}


@app.get("/info")
def info():
    """返回模型信息。"""
    return {
        "model_type": model_type,
        "img_size": IMG_SIZE,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> JSONResponse:
    """分割单张图片，返回掩码信息。"""
    if model is None:
        raise HTTPException(503, "Model not loaded")

    contents = file.file.read()
    img = Image.open(io.BytesIO(contents))

    tensor = _preprocess(img)
    logits = _run_inference(tensor)

    mask = np.argmax(logits, axis=1)[0]
    return JSONResponse({
        "filename": file.filename,
        "mask_shape": list(mask.shape),
        "class_distribution": {
            CLASS_NAMES[i]: int(np.sum(mask == i))
            for i in range(NUM_CLASSES)
        },
    })


@app.post("/overlay")
def overlay(file: UploadFile = File(...), alpha: float = 0.5) -> StreamingResponse:
    """分割图片并叠加彩色掩码，返回 JPG 图片。"""
    if model is None:
        raise HTTPException(503, "Model not loaded")

    contents = file.file.read()
    img_pil = Image.open(io.BytesIO(contents))
    original = np.array(img_pil.convert("RGB"))

    original = cv2.resize(original, (IMG_SIZE[1], IMG_SIZE[0]))

    tensor = _preprocess(img_pil)
    logits = _run_inference(tensor)
    mask_rgb = _postprocess(logits)

    blended = (original * (1 - alpha) + mask_rgb * alpha).astype(np.uint8)

    _, buf = cv2.imencode(".jpg", cv2.cvtColor(blended, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/jpeg")


@app.post("/batch")
def batch(files: list[UploadFile] = File(...)) -> JSONResponse:
    """批量推理。"""
    if model is None:
        raise HTTPException(503, "Model not loaded")
    if len(files) > 16:
        raise HTTPException(400, "Max 16 images per batch")

    results = []
    for f in files:
        try:
            contents = f.file.read()
            img = Image.open(io.BytesIO(contents))
            tensor = _preprocess(img)
            logits = _run_inference(tensor)
            pred = np.argmax(logits, axis=1)[0]
            results.append({
                "filename": f.filename,
                "shape": list(pred.shape),
                "status": "ok",
            })
        except Exception as e:
            results.append({"filename": f.filename, "status": "error", "error": str(e)})

    return JSONResponse({"batch_size": len(results), "results": results})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=6006, workers=4)
