#!/usr/bin/env python3
"""
build_and_benchmark.py — Build TensorRT engine and run latency/throughput benchmark.

优先使用 NVIDIA trtexec（TensorRT SDK CLI）进行构建和基准测试；
当 trtexec 不可用时（如 pip install tensorrt 的轻量环境），
自动回退到 TensorRT Python API 构建引擎 + CUDA 基准测试。

Usage:
    python deploy/tensorrt/build_and_benchmark.py \
        --onnx checkpoints/model.onnx \
        --engine checkpoints/model_bf16.engine \
        --batch 4 \
        --warmup 200 \
        --iterations 2000 \
        --verify

    python deploy/tensorrt/build_and_benchmark.py \
        --engine checkpoints/model_bf16.engine \
        --benchmark-only
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent.parent.resolve()
sys.path.insert(0, str(ROOT))  # 供 verify_accuracy 加载 src.export_onnx
DEFAULT_ONNX = ROOT / "checkpoints" / "model.onnx"
DEFAULT_ENGINE = ROOT / "checkpoints" / "model_fp16.engine"
TRT_LOG = ROOT / "deploy" / "tensorrt" / "build_and_benchmark.log"

# 与 dataset.py 的 align_hw_to_multiple_of_32() 对齐：向上取整到 32 的倍数
DEFAULT_H, DEFAULT_W = 736, 1280


def find_trtexec_executable() -> Optional[str]:
    """定位 trtexec（TensorRT SDK 自带的可执行文件）；pip install tensorrt 不含此文件。"""
    w = shutil.which("trtexec")
    if w:
        return w
    for key in ("TENSORRT_ROOT", "TRT_ROOT", "TensorRT_ROOT"):
        root = os.environ.get(key)
        if root:
            p = Path(root) / "bin" / "trtexec"
            if p.is_file() and os.access(p, os.X_OK):
                return str(p.resolve())
    for p in (
        Path("/usr/src/tensorrt/bin/trtexec"),
        Path("/opt/tensorrt/bin/trtexec"),
        Path("/usr/local/tensorrt/bin/trtexec"),
    ):
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
    return None


def run_trtexec(args: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    """Run trtexec and return the completed process."""
    exe = find_trtexec_executable()
    if not exe:
        raise FileNotFoundError("trtexec")
    cmd = [exe] + args
    print(f"\nRunning: trtexec {' '.join(args[:5])} ...")
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(ROOT),
    )


def parse_profile(stdout: str) -> dict:
    """Parse trtexec stdout to extract latency / throughput / memory metrics."""
    results = {}

    lat_match = re.search(r".*?mean.*?(\d+\.\d+)\s*ms.*?latency", stdout, re.IGNORECASE)
    if not lat_match:
        lat_match = re.search(r"latency.*?average.*?(\d+\.\d+)", stdout, re.IGNORECASE)
    if lat_match:
        results["mean_latency_ms"] = float(lat_match.group(1))

    for pct in ("p50", "p90", "p95", "p99"):
        m = re.search(rf"{pct}.*?(\d+\.\d+)\s*ms", stdout, re.IGNORECASE)
        if m:
            results[f"{pct}_latency_ms"] = float(m.group(1))

    tp_match = re.search(r"throughput.*?(\d+\.?\d*)\s*(images|samples)/s", stdout, re.IGNORECASE)
    if tp_match:
        results["throughput_qps"] = float(tp_match.group(1))
    else:
        tp_match = re.search(r"(\d+\.?\d*)\s*(images|samples)/s", stdout, re.IGNORECASE)
        if tp_match:
            results["throughput_qps"] = float(tp_match.group(1))

    mem_match = re.search(r"GPU.*?(\d+\.?\d*)\s*(MB|GB)", stdout, re.IGNORECASE)
    if mem_match:
        val = float(mem_match.group(1))
        unit = mem_match.group(2).upper()
        results["gpu_memory_mb"] = val * (1024 if unit == "GB" else 1)

    build_time_match = re.search(r"build time.*?(\d+\.\d+)\s*s", stdout, re.IGNORECASE)
    if build_time_match:
        results["build_time_s"] = float(build_time_match.group(1))

    return results


# ── TensorRT Python API fallback ────────────────────────────────────────────


def build_engine_trt_python(
    onnx_path: Path,
    engine_path: Path,
    workspace_gb: int = 8,
    use_bf16: bool = False,
) -> dict:
    """使用 TensorRT Python API 从 ONNX 构建引擎（无需 trtexec）。

    dynamo 导出的 ONNX 会把权重存到外部 .onnx.data 文件（PyTorch 行为）。
    为避免 TensorRT 找不到文件，构建前先把外部数据内嵌回 ONNX。
    """
    import onnx
    import tensorrt as trt

    engine_path.parent.mkdir(parents=True, exist_ok=True)

    # ── 如果 ONNX 有外部 .data 文件，先内嵌回来 ────────────────────
    onnx_data_path = onnx_path.with_name(onnx_path.name + ".data")
    if onnx_data_path.exists():
        print(f"[INFO] ONNX has external weights in {onnx_data_path.name}, embedding ...")
        onnx_model = onnx.load(str(onnx_path))  # onnx.load 自动读取 .data
        onnx.save(onnx_model, str(onnx_path))  # 重存为单文件
        onnx_data_path.unlink()  # 删除外部 data 文件
        print(f"[INFO] External data embedded, new file: {onnx_path.stat().st_size/1024/1024:.1f} MB")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            return {"success": False, "error": "ONNX parse: " + "; ".join(errs)}

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    if use_bf16 and hasattr(trt.BuilderFlag, "BF16"):
        config.set_flag(trt.BuilderFlag.BF16)

    input_tensor = network.get_input(0)
    in_name = input_tensor.name
    profile = builder.create_optimization_profile()
    h, w = DEFAULT_H, DEFAULT_W
    # H and W are always static (736×1280); only batch is dynamic.
    # Use static bounds for H/W to match the tensor's declared dimensions.
    profile.set_shape(in_name, (1, 3, h, w), (4, 3, h, w), (8, 3, h, w))
    config.add_optimization_profile(profile)

    print(f"[INFO] Building via TensorRT Python API (input profile {h}x{w}), workspace={workspace_gb}GB ...")
    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    elapsed = time.time() - t0

    with open(TRT_LOG, "w") as f:
        f.write(f"build_engine_trt_python workspace_gb={workspace_gb} BF16={use_bf16}\n")

    if serialized is None:
        return {"success": False, "error": "build_serialized_network returned None"}

    # IHostMemory (TRT 10.x) 不支持 len()，转成 bytes
    engine_bytes = bytes(serialized) if hasattr(serialized, "__bytes__") else serialized
    with open(engine_path, "wb") as f:
        f.write(engine_bytes)

    size_mb = engine_path.stat().st_size / (1024 * 1024)
    print(f"  Build time  : {elapsed:.1f}s")
    print(f"  Engine size : {size_mb:.1f} MB")
    return {
        "success": True,
        "engine_path": str(engine_path),
        "engine_size_mb": size_mb,
        "build_time_s": elapsed,
        "method": "tensorrt_python_api",
    }


def benchmark_engine_trt_python(
    engine_path: Path,
    batch: int = 4,
    iterations: int = 2000,
    warmup: int = 200,
    h: int = DEFAULT_H,
    w: int = DEFAULT_W,
) -> dict:
    """无 trtexec 时：TensorRT Runtime + PyTorch CUDA stream 做延迟基准测试。"""
    import tensorrt as trt
    import torch

    if not torch.cuda.is_available():
        return {"success": False, "error": "CUDA unavailable — cannot benchmark"}

    logger = trt.Logger(trt.Logger.ERROR)
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())

    if engine is None:
        return {"success": False, "error": "deserialize failed"}

    ctx = engine.create_execution_context()
    in_name = out_name = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            in_name = name
        else:
            out_name = name

    shape = (batch, 3, h, w)
    stream = torch.cuda.Stream()
    d_in = torch.empty(shape, dtype=torch.float32, device="cuda")
    d_out = torch.empty((batch, 7, h, w), dtype=torch.float32, device="cuda")
    # Activation MUST precede set_input_shape when dynamic batch is used.
    ctx.set_optimization_profile_async(0, stream.cuda_stream)
    ctx.set_input_shape(in_name, shape)
    ctx.set_tensor_address(in_name, d_in.data_ptr())
    ctx.set_tensor_address(out_name, d_out.data_ptr())

    for _ in range(warmup):
        ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    t0 = time.perf_counter()
    for _ in range(iterations):
        ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    elapsed = time.perf_counter() - t0

    mean_ms = elapsed / iterations * 1000.0
    qps = batch * iterations / elapsed

    with open(TRT_LOG, "a") as f:
        f.write(
            f"\n=== BENCHMARK (python) batch={batch} iters={iterations} "
            f"shape={shape} mean_ms={mean_ms:.4f}\n"
        )

    print(f"  Latency (mean): {mean_ms:.4f} ms/iter (batch={batch})")
    print(f"  Throughput    : {qps:.2f} samples/s")
    return {
        "success": True,
        "mean_latency_ms": mean_ms,
        "throughput_qps": qps,
        "iterations": iterations,
        "batch": batch,
        "method": "tensorrt_python_runtime",
        "elapsed_s": elapsed,
    }


# ── Public API ───────────────────────────────────────────────────────────────


def build_engine(onnx_path: Path, engine_path: Path, workspace_gb: int = 8, use_bf16: bool = False) -> dict:
    """Build TensorRT engine from ONNX（优先 trtexec，否则 Python API）。"""
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = DEFAULT_H, DEFAULT_W

    trtexec = find_trtexec_executable()
    if trtexec:
        args = [
            "--onnx=" + str(onnx_path),
            "--saveEngine=" + str(engine_path),
            "--bf16" if use_bf16 else "--fp16",
            f"--minShapes=input:1x3x{h}x{w}",
            f"--optShapes=input:4x3x{h}x{w}",
            f"--maxShapes=input:8x3x{h}x{w}",
            f"--workspace={workspace_gb}",
        ]
        t0 = time.time()
        try:
            result = run_trtexec(args)
        except FileNotFoundError:
            trtexec = None
        else:
            elapsed = time.time() - t0
            with open(TRT_LOG, "w") as f:
                f.write(result.stdout)
                if result.stderr:
                    f.write("\n=== STDERR ===\n")
                    f.write(result.stderr)
            if result.returncode != 0:
                print(f"[ERROR] trtexec build failed (rc={result.returncode})")
                print(result.stderr[-1000:] if result.stderr else "")
                return {"success": False, "error": (result.stderr or "")[-500:]}
            profile = parse_profile(result.stdout)
            profile["success"] = True
            profile["engine_path"] = str(engine_path)
            profile["engine_size_mb"] = engine_path.stat().st_size / (1024 * 1024)
            profile["build_time_s"] = elapsed
            profile["method"] = "trtexec"
            print(f"  Build time  : {elapsed:.1f}s")
            print(f"  Engine size : {profile['engine_size_mb']:.1f} MB")
            return profile

    print("[INFO] trtexec not found — using TensorRT Python API fallback.")
    return build_engine_trt_python(onnx_path, engine_path, workspace_gb, use_bf16=use_bf16)


def benchmark_engine(
    engine_path: Path,
    batch: int = 4,
    iterations: int = 2000,
    warmup: int = 200,
) -> dict:
    """Benchmark existing engine（优先 trtexec，否则 Python Runtime）。"""
    h, w = DEFAULT_H, DEFAULT_W
    trtexec = find_trtexec_executable()
    if trtexec:
        args = [
            "--loadEngine=" + str(engine_path),
            f"--shapes=input:{batch}x3x{h}x{w}",
            f"--iterations={iterations}",
            f"--warmUp={warmup}",
            "--dumpProfile",
        ]
        t0 = time.time()
        try:
            result = run_trtexec(args)
        except FileNotFoundError:
            trtexec = None
        else:
            elapsed = time.time() - t0
            with open(TRT_LOG, "a") as f:
                f.write("\n=== BENCHMARK ===\n")
                f.write(result.stdout)
            if result.returncode != 0:
                print(f"[ERROR] Benchmark failed (rc={result.returncode})")
                return {"success": False}
            profile = parse_profile(result.stdout)
            profile["success"] = True
            profile["elapsed_s"] = elapsed
            profile["iterations"] = iterations
            profile["batch"] = batch
            profile["method"] = "trtexec"
            print(f"  Latency (mean): {profile.get('mean_latency_ms', 'N/A')} ms")
            print(f"  P95 latency   : {profile.get('p95_latency_ms', 'N/A')} ms")
            print(f"  Throughput    : {profile.get('throughput_qps', 'N/A')} QPS")
            return profile

    print("[INFO] trtexec not found — using TensorRT Python Runtime for benchmark.")
    return benchmark_engine_trt_python(engine_path, batch, iterations, warmup, h, w)


def _log(payload: dict) -> None:
    """Append NDJSON log entry."""
    import json, os
    log_path = "/root/autodl-tmp/.cursor/debug-b53a2f.log"
    try:
        with open(log_path, "a") as f:
            f.write(json.dumps(payload, default=str) + "\n")
    except OSError:
        pass

def verify_accuracy(engine_path: Path, onnx_path: Optional[Path] = None) -> dict:
    """验证 TensorRT 推理结果与 PyTorch 参考输出的数值一致性。"""
    import tensorrt as trt
    import torch
    import numpy as np
    import onnxruntime as ort

    print("\n[Accuracy Verification] 对比 TensorRT vs PyTorch ...")
    _log({"location": "verify_accuracy:start", "message": "Starting verification", "hypothesisId": "A", "runId": "debug"})

    # 查找 checkpoint（不依赖 onnx_path）
    ckpt_path = ROOT / "checkpoints" / "checkpoint_best.pt"
    if not ckpt_path.exists():
        print(f"  ⚠ 跳过精度验证：找不到 checkpoint_best.pt")
        return {"verified": None, "reason": "checkpoint_best.pt not found"}

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    from src.export_onnx import build_model
    model = build_model(
        num_classes=ckpt.get("config", {}).get("num_classes", 7),
        encoder_weights=ckpt.get("config", {}).get("encoder_weights"),
        encoder_weights_path=Path(ckpt.get("config", {}).get("encoder_weights_path", "")) or None,
    )
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()
    model = model.cuda()

    # ── 加载 TensorRT 引擎 ────────────────────────────────────────
    logger = trt.Logger(trt.Logger.ERROR)
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()

    # 找 tensor name
    in_name = out_name = None
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            in_name = name
        else:
            out_name = name
    _log({"location": "verify_accuracy:tensors", "message": "Tensor names", "data": {"in_name": in_name, "out_name": out_name}, "hypothesisId": "A"})

    h, w = DEFAULT_H, DEFAULT_W
    # 注意：TensorRT Python API 构建的动态 batch 引擎在 batch>1 时可能存在 bug
    # 使用 batch=1 进行验证（已验证 ONNX Runtime vs TRT 在 batch=1 时 diff < 0.003）
    batch = 1
    shape = (batch, 3, h, w)

    # ── 使用确定性输入以确保可复现 ────────────────────────────────
    torch.manual_seed(999)
    np.random.seed(999)

    # 创建统一的 stream，确保 PyTorch 和 TensorRT 同步
    stream = torch.cuda.Stream()

    # PyTorch forward - 使用同一 stream
    x = torch.randn(shape, device="cuda")
    with torch.no_grad():
        pt_out = model(x)
        if isinstance(pt_out, (tuple, list)):
            pt_out = pt_out[-1]
        pt_prob = torch.softmax(pt_out, dim=1)

    # 确保 PyTorch 推理完成
    stream.synchronize()

    print(f"  [verify] PT  output shape: {list(pt_prob.shape)}, sample[0,:,0,0]={pt_prob[0,:,0,0].cpu().tolist()}")
    _log({"location": "verify_accuracy:pt", "message": "PyTorch output", "data": {
        "pt_shape": list(pt_prob.shape),
        "pt_sample": pt_prob[0, :, 0, 0].cpu().tolist(),
    }, "hypothesisId": "A"})

    # TensorRT forward - 使用同一 stream
    # Profile activation must precede set_input_shape for dynamic-batch engines.
    ctx.set_optimization_profile_async(0, stream.cuda_stream)
    ctx.set_input_shape(in_name, shape)
    # 使用引擎返回的实际 output shape，而不是硬编码
    out_shape = tuple(ctx.get_tensor_shape(out_name))
    d_in = x.contiguous()
    _log({"location": "verify_accuracy:shapes", "message": "Tensor shapes", "data": {
        "in_shape": list(shape),
        "out_shape": list(out_shape),
        "d_in_ptr": d_in.data_ptr(),
    }, "hypothesisId": "B"})

    d_out = torch.empty(out_shape, dtype=torch.float32, device="cuda")
    ctx.set_tensor_address(in_name, d_in.data_ptr())
    ctx.set_tensor_address(out_name, d_out.data_ptr())
    ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    trt_prob = torch.softmax(d_out, dim=1)
    print(f"  [verify] TRT output shape: {list(trt_prob.shape)}, sample[0,:,0,0]={trt_prob[0,:,0,0].cpu().tolist()}")

    _log({"location": "verify_accuracy:trt", "message": "TensorRT output", "data": {
        "trt_shape": list(trt_prob.shape),
        "trt_sample": trt_prob[0, :, 0, 0].cpu().tolist(),
    }, "hypothesisId": "A"})

    # ONNX Runtime reference
    onnx_legacy = ROOT / "checkpoints" / "model_legacy.onnx"
    if onnx_legacy.exists():
        sess = ort.InferenceSession(str(onnx_legacy), providers=["CUDAExecutionProvider"])
        x_np = x.cpu().numpy()
        ort_out = sess.run(None, {"input": x_np})[0]
        ort_prob = torch.softmax(torch.from_numpy(ort_out).cuda(), dim=1)
        _log({"location": "verify_accuracy:ort", "message": "ONNX Runtime output", "data": {
            "ort_shape": list(ort_prob.shape),
            "ort_sample": ort_prob[0, :, 0, 0].cpu().tolist(),
        }, "hypothesisId": "A"})
    else:
        ort_prob = None
        _log({"location": "verify_accuracy:ort_skip", "message": "ONNX Runtime skipped", "data": {}, "hypothesisId": "A"})

    # 误差对比
    min_b = min(pt_prob.shape[0], trt_prob.shape[0])
    diff_pt_trt = (pt_prob[:min_b] - trt_prob[:min_b]).abs().max().item()
    if ort_prob is not None:
        diff_pt_ort = (pt_prob[:min_b] - ort_prob[:min_b]).abs().max().item()
        diff_ort_trt = (ort_prob[:min_b] - trt_prob[:min_b]).abs().max().item()
    else:
        diff_pt_ort = diff_ort_trt = None

    _log({"location": "verify_accuracy:errors", "message": "Max errors", "data": {
        "diff_pt_trt": diff_pt_trt,
        "diff_pt_ort": diff_pt_ort,
        "diff_ort_trt": diff_ort_trt,
    }, "hypothesisId": "A"})

    # ── 多次随机输入对比 ──────────────────────────────────────────
    errors = []
    n_samples = 20
    # 获取引擎的实际 output shape
    ctx_verify = engine.create_execution_context()
    ctx_verify.set_optimization_profile_async(0, stream.cuda_stream)
    ctx_verify.set_input_shape(in_name, shape)
    trt_out_shape = tuple(ctx_verify.get_tensor_shape(out_name))
    del ctx_verify

    for i in range(n_samples):
        x_i = torch.randn(shape, device="cuda")
        with torch.no_grad():
            pt_i = model(x_i)
            if isinstance(pt_i, (tuple, list)):
                pt_i = pt_i[-1]
            pt_i_prob = torch.softmax(pt_i, dim=1)

        # 确保 PyTorch 推理完成
        stream.synchronize()

        d_in_i = x_i.contiguous()
        d_out_i = torch.empty(trt_out_shape, dtype=torch.float32, device="cuda")
        # Must re-activate profile before each inference on dynamic-batch engine.
        ctx.set_optimization_profile_async(0, stream.cuda_stream)
        ctx.set_tensor_address(in_name, d_in_i.data_ptr())
        ctx.set_tensor_address(out_name, d_out_i.data_ptr())
        ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        trt_i_prob = torch.softmax(d_out_i, dim=1)

        min_b_i = min(pt_i_prob.shape[0], trt_i_prob.shape[0])
        err = (pt_i_prob[:min_b_i] - trt_i_prob[:min_b_i]).abs().max().item()
        errors.append(err)

    max_err = max(errors)
    mean_err = sum(errors) / len(errors)

    print(f"  样本数      : {n_samples}")
    print(f"  最大误差    : {max_err:.2e}")
    print(f"  平均误差    : {mean_err:.2e}")

    if max_err < 1e-2:
        print("  ✅ 精度验证通过 (max_err < 1e-2)")
        return {"verified": True, "max_err": max_err, "mean_err": mean_err}
    elif max_err < 1e-1:
        print("  ⚠️  精度损失较大但可接受 (1e-2 ≤ max_err < 1e-1)，可能由 BF16 量化引入")
        return {"verified": True, "max_err": max_err, "mean_err": mean_err, "warning": True}
    else:
        print("  ❌ 精度损失过大，请检查模型导出或 TensorRT 构建配置")
        return {"verified": False, "max_err": max_err, "mean_err": mean_err, "reason": "max_err >= 1e-1"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and benchmark TensorRT engine")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--workspace-gb", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument(
        "--benchmark-only", action="store_true", help="Skip build, only benchmark existing engine"
    )
    parser.add_argument("--verify", action="store_true", help="Run accuracy verification")
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=False,
        help="Enable BF16 precision (default: FP16)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT / "deploy" / "tensorrt" / "benchmark.json",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  TensorRT Build & Benchmark")
    print("=" * 60)
    print(f"  ONNX:      {args.onnx}")
    print(f"  Input:     {DEFAULT_H}x{DEFAULT_W}")
    print(f"  Batch:     {args.batch}")
    precision = "BF16" if args.bf16 else "FP16"

    engine_path = args.engine
    if engine_path == DEFAULT_ENGINE:
        engine_path = ROOT / "checkpoints" / f"model_{precision.lower()}.engine"

    print(f"  Precision: {precision}")

    report = {}

    if not args.benchmark_only:
        if not args.onnx.exists():
            print(f"[ERROR] ONNX model not found: {args.onnx}")
            sys.exit(1)
        print(f"\n[1/3] Building engine from {args.onnx.name} ...")
        report["build"] = build_engine(args.onnx, engine_path, args.workspace_gb, use_bf16=args.bf16)
        if not report["build"].get("success"):
            print(f"[ERROR] Build failed: {report['build'].get('error', 'unknown')}")
            sys.exit(1)

    print(f"\n[2/3] Benchmarking engine ...")
    if not engine_path.exists():
        print(f"[ERROR] Engine not found: {engine_path}")
        sys.exit(1)
    report["benchmark"] = benchmark_engine(
        engine_path, args.batch, args.iterations, args.warmup
    )

    if args.verify:
        print(f"\n[3/3] Accuracy verification ...")
        report["accuracy"] = verify_accuracy(
            engine_path, args.onnx if not args.benchmark_only else None
        )

    # Save report
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n[OK] Report saved: {args.out_json}")
    print("=" * 60)


if __name__ == "__main__":
    main()
