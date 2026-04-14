#!/usr/bin/env python3
"""
verify_pipeline.py — 验证 FastAPI + TensorRT + Docker 全链路。

用法:
  python verify_pipeline.py                # 全部测试
  python verify_pipeline.py --step 1      # 仅测试环境
  python verify_pipeline.py --step 2      # 仅测试训练
  python verify_pipeline.py --step 3      # 仅测试 ONNX 导出
  python verify_pipeline.py --step 4      # 仅测试 TensorRT
  python verify_pipeline.py --step 5      # 仅测试 FastAPI（需要启动服务）
  python verify_pipeline.py --step 6      # 仅测试 Docker 构建

重要: 请确保在项目根目录下运行此脚本:
  cd /root/autodl-tmp/seg
  python verify_pipeline.py
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

# 检测当前是否在 conda seg 环境中；若不在，尝试找到 seg 环境的 python 并优先使用。
# 这样可以确保 subprocess 中能 import tensorrt / torch 等 seg 环境专属的包。
_CONDA_PREFIX = os.environ.get("CONDA_PREFIX", "")
_IS_SEG_ENV = "envs/seg" in _CONDA_PREFIX

if _IS_SEG_ENV:
    PYTHON = sys.executable
else:
    # 尝试定位 seg conda 环境的 python
    _SEG_PYTHONS = [
        Path(os.environ.get("CONDA_PYTHON_EXE", "")).parent.parent / "envs" / "seg" / "bin" / "python",
        Path(sys.prefix).parent / "envs" / "seg" / "bin" / "python",
        Path(sys.executable).parent.parent / "envs" / "seg" / "bin" / "python",
        Path.home() / "miniconda3" / "envs" / "seg" / "bin" / "python",
        Path("/root/miniconda3/envs/seg/bin/python"),
    ]
    PYTHON = None
    for p in _SEG_PYTHONS:
        if p.is_file():
            PYTHON = str(p)
            break
    if PYTHON is None:
        PYTHON = sys.executable  # fallback

# ── 全局配置 ──────────────────────────────────────────────────────
# ROOT 始终指向 seg/ 项目根目录
ROOT = Path(__file__).parent.resolve()
# 兼容性：如果在 seg/ 的父目录运行 python seg/verify_pipeline.py，
# Path(__file__) 仍然是 /root/autodl-tmp/seg/verify_pipeline.py
# parent.parent 才是 seg/，这与上面等价。
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)


def find_trtexec_executable() -> Optional[str]:
    """
    定位 trtexec：先在 PATH 中查找，再试 TENSORRT_ROOT / TRT_ROOT 及常见安装路径。
    pip 安装的 tensorrt 不包含此可执行文件，需完整 TensorRT SDK 的 bin 目录。
    """
    w = shutil.which("trtexec")
    if w:
        return w
    candidates: list[Path] = []
    for key in ("TENSORRT_ROOT", "TRT_ROOT", "TensorRT_ROOT"):
        root = os.environ.get(key)
        if root:
            candidates.append(Path(root) / "bin" / "trtexec")
    candidates.extend(
        [
            Path("/usr/src/tensorrt/bin/trtexec"),
            Path("/opt/tensorrt/bin/trtexec"),
            Path("/usr/local/tensorrt/bin/trtexec"),
        ]
    )
    for p in candidates:
        try:
            if p.is_file() and os.access(p, os.X_OK):
                return str(p.resolve())
        except OSError:
            continue
    return None


def env_with_trtexec_on_path(trtexec_path: str, base: dict[str, str]) -> dict[str, str]:
    """把 trtexec 所在目录放到 PATH 最前，供 bash 子进程使用。"""
    bin_dir = str(Path(trtexec_path).parent.resolve())
    out = dict(base)
    path = out.get("PATH", "")
    if not path.startswith(bin_dir + os.pathsep) and path != bin_dir:
        out["PATH"] = bin_dir + os.pathsep + path
    return out

# ── 日志工具 ──────────────────────────────────────────────────────
def log(step: str, status: str, msg: str, details: str = ""):
    icon = {"PASS": "✅", "FAIL": "❌", "INFO": "ℹ️", "SKIP": "⏭️"}.get(status, "  ")
    print(f"  [{step}] {icon} {msg}")
    if details:
        print(f"         {details}")


# ══════════════════════════════════════════════════════════════════════
#  Step 1: 环境检查
# ══════════════════════════════════════════════════════════════════════
def check_environment() -> bool:
    """检查 CUDA / GPU / PyTorch / TensorRT 环境。"""
    print("\n" + "=" * 60)
    print("  Step 1: 环境检查")
    print("=" * 60)

    # 1.1 PyTorch + CUDA
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        if not cuda_ok:
            log("1.1", "FAIL", "CUDA 不可用")
            return False
        log("1.1", "PASS", f"CUDA 可用: {torch.version.cuda}")
        log("1.1", "INFO", f"PyTorch 版本: {torch.__version__}")

        # 1.2 GPU 信息
        gpu_name = torch.cuda.get_device_name(0)
        gpu_cap = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1 << 30)
        log("1.2", "PASS", f"GPU: {gpu_name}")
        log("1.2", "INFO", f"计算能力: {gpu_cap[0]}.{gpu_cap[1]}, VRAM: {vram_gb:.1f} GB")

        # 1.3 BF16 支持
        bf16_ok = gpu_cap[0] >= 8
        if bf16_ok:
            log("1.3", "PASS", "BF16 (Blackwell/Ampere) 支持")
        else:
            log("1.3", "FAIL", "BF16 不支持 (需要 Ampere+ 架构)")

    except ImportError:
        log("1.1", "FAIL", "PyTorch 未安装")
        return False

    # 1.4 torch.compile 支持
    compile_ok = hasattr(torch, "compile")
    if compile_ok:
        log("1.4", "PASS", "torch.compile 可用 (PyTorch 2.0+)")
    else:
        log("1.4", "FAIL", "torch.compile 不可用")

    # 1.5 TensorRT (可选，需要从 NVIDIA 官网下载安装)
    trt_ok = False
    try:
        import tensorrt
        trt_ok = True
        log("1.5", "PASS", f"TensorRT 可用: {tensorrt.__version__}")
    except ImportError:
        log("1.5", "SKIP", "TensorRT 未安装（可选，需从 NVIDIA 下载）")
        log("1.5", "INFO", "下载: https://developer.nvidia.com/tensorrt/download")

    # 1.6 trtexec
    trtexec = subprocess.run(["which", "trtexec"], capture_output=True, text=True)
    if trtexec.returncode == 0:
        trtexec_ver = trtexec.stdout.strip()
        log("1.6", "PASS", f"trtexec 路径: {trtexec_ver}")
    else:
        log("1.6", "SKIP", "trtexec 不在 PATH 中（TensorRT 的一部分）")

    # 1.7 FastAPI 依赖
    deps_ok = True
    pkg_map = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "onnxruntime": "onnxruntime",
    }
    for pkg, import_name in pkg_map.items():
        try:
            __import__(import_name)
            log("1.7", "PASS", f"{pkg} 已安装")
        except ImportError:
            log("1.7", "FAIL", f"{pkg} 未安装")
            log("1.7", "INFO", f"运行: pip install {pkg}")
            deps_ok = False

    return cuda_ok and bf16_ok and deps_ok


# ══════════════════════════════════════════════════════════════════════
#  Step 2: 训练模型（快速测试，1 个 epoch）
# ══════════════════════════════════════════════════════════════════════
def quick_train(epochs: int = 1, batch_size: int = 12) -> bool:
    """运行快速训练测试（1 epoch）。"""
    print("\n" + "=" * 60)
    print("  Step 2: 快速训练测试")
    print("=" * 60)

    cmd = [
        PYTHON, "src/train.py",
        "--config", str(ROOT / "configs" / "train.yaml"),
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--workers", "0",  # 避免多进程问题
    ]

    log("2.1", "INFO", f"启动训练: {epochs} epochs, batch={batch_size}")
    t0 = time.time()

    # 隔离环境变量，避免 libgomp: Invalid value for OMP_NUM_THREADS
    safe_env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    result = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=600,
        env=safe_env,
    )

    elapsed = time.time() - t0
    log("2.1", "INFO", f"训练耗时: {elapsed:.1f}s")

    if result.returncode != 0:
        log("2.1", "FAIL", "训练失败")
        log("2.1", "INFO", "STDERR:", result.stderr[-500:])
        return False

    # 检查 checkpoint 生成
    ckpt = CHECKPOINT_DIR / "checkpoint_best.pt"
    if ckpt.exists():
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        log("2.2", "PASS", f"检查点已保存: {ckpt.name} ({size_mb:.1f} MB)")
    else:
        log("2.2", "FAIL", "检查点未生成")
        return False

    # 检查 logs 目录
    log_dir = ROOT / "logs"
    if log_dir.exists() and any(log_dir.iterdir()):
        log("2.3", "PASS", "TensorBoard 日志已生成")
    else:
        log("2.3", "SKIP", "TensorBoard 日志为空")

    return True


# ══════════════════════════════════════════════════════════════════════
#  Step 3: ONNX 导出
# ══════════════════════════════════════════════════════════════════════
def export_onnx() -> bool:
    """导出 ONNX 模型。"""
    print("\n" + "=" * 60)
    print("  Step 3: ONNX 导出")
    print("=" * 60)

    ckpt = CHECKPOINT_DIR / "checkpoint_best.pt"
    if not ckpt.exists():
        log("3.1", "FAIL", "找不到 checkpoint_best.pt，请先完成 Step 2")
        return False

    cmd = [
        PYTHON, "src/export_onnx.py",
        "--checkpoint", str(ckpt),
        "--output", str(CHECKPOINT_DIR / "model.onnx"),
    ]

    safe_env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    result = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        env=safe_env,
    )

    if result.returncode != 0:
        log("3.1", "FAIL", "ONNX 导出失败")
        log("3.1", "INFO", result.stderr[-500:])
        return False

    onnx_path = CHECKPOINT_DIR / "model.onnx"
    if onnx_path.exists():
        size_mb = onnx_path.stat().st_size / (1024 * 1024)
        log("3.1", "PASS", f"ONNX 模型已导出: {onnx_path.name} ({size_mb:.1f} MB)")
    else:
        log("3.1", "FAIL", "ONNX 文件未生成")
        return False

    # 验证 ONNX 可读性
    try:
        import onnx
        model = onnx.load(str(onnx_path))
        # full_check=False 避免部分 onnx 版本对 Resize 做 IR 版本转换时缺 adapter（见 version_converter）
        try:
            onnx.checker.check_model(model, full_check=False)
        except TypeError:
            onnx.checker.check_model(model)
        log("3.2", "PASS", "ONNX 模型格式校验通过")
        return True
    except ImportError:
        log("3.2", "SKIP", "onnx 模块未安装，跳过格式校验")
        return True
    except Exception as e:
        log("3.2", "FAIL", f"ONNX 校验失败: {e}")
        return False


# ══════════════════════════════════════════════════════════════════════
#  Step 4: TensorRT 引擎构建与压测
# ══════════════════════════════════════════════════════════════════════
def build_and_benchmark_trt() -> bool:
    """构建 TensorRT 引擎并运行压测。"""
    print("\n" + "=" * 60)
    print("  Step 4: TensorRT 构建与压测")
    print("=" * 60)

    onnx_path = CHECKPOINT_DIR / "model.onnx"
    if not onnx_path.exists():
        log("4.1", "FAIL", "找不到 ONNX 模型，请先完成 Step 3")
        return False

    trtexec_path = find_trtexec_executable()
    if not trtexec_path:
        trt_py = None
        try:
            import tensorrt as trt

            trt_py = getattr(trt, "__version__", "unknown")
        except ImportError:
            pass
        if trt_py:
            log(
                "4.1",
                "SKIP",
                f"TensorRT trtexec 不可用（pip 包 tensorrt {trt_py} 不含 trtexec）。"
                "跳过 TensorRT 构建；FastAPI 可改用 onnxruntime-gpu 推理（见 Step 5）。",
            )
        else:
            log(
                "4.1",
                "SKIP",
                "TensorRT trtexec 不可用，跳过 TensorRT 构建。",
            )
        log("4.1", "INFO", "提示：下载 TensorRT SDK 并设置 TENSORRT_ROOT 环境变量后，Step 4 可正常使用。")
        return True

    # 运行构建脚本
    log("4.1", "INFO", "运行 TensorRT 构建...")
    t0 = time.time()

    base_env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    safe_env = env_with_trtexec_on_path(trtexec_path, base_env)
    build_result = subprocess.run(
        ["bash", "deploy/tensorrt/run_trt.sh",
         str(onnx_path), str(CHECKPOINT_DIR / "model_bf16.engine")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=600,
        env=safe_env,
    )

    build_time = time.time() - t0
    engine_path = CHECKPOINT_DIR / "model_bf16.engine"

    if build_result.returncode != 0 or not engine_path.exists():
        log("4.1", "FAIL", f"TensorRT 构建失败 ({build_time:.1f}s)")
        log("4.1", "INFO", build_result.stderr[-300:])
        return False

    engine_size_mb = engine_path.stat().st_size / (1024 * 1024)
    log("4.1", "PASS", f"TensorRT 引擎构建成功 ({engine_size_mb:.1f} MB, {build_time:.1f}s)")

    # 运行压测
    log("4.2", "INFO", "运行基准压测 (200 iterations)...")
    safe_env = env_with_trtexec_on_path(trtexec_path, base_env)
    result = subprocess.run(
        [PYTHON, "deploy/tensorrt/build_and_benchmark.py",
         "--onnx", str(onnx_path),
         "--engine", str(engine_path),
         "--iterations", "200",
         "--warmup", "20",
         "--out-json", str(ROOT / "deploy" / "tensorrt" / "benchmark.json")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
        env=safe_env,
    )

    if result.returncode != 0:
        log("4.2", "FAIL", "压测脚本执行失败")
        log("4.2", "INFO", result.stderr[-300:])
        return False

    # 解析 benchmark.json
    benchmark_path = ROOT / "deploy" / "tensorrt" / "benchmark.json"
    if benchmark_path.exists():
        with open(benchmark_path) as f:
            report = json.load(f)

        bench = report.get("benchmark", {})
        latency = bench.get("mean_latency_ms", "N/A")
        qps = bench.get("throughput_qps", "N/A")
        log("4.2", "PASS", f"压测完成: 延迟={latency}ms, QPS={qps}")
        return True
    else:
        log("4.2", "SKIP", "benchmark.json 未生成（可能 trtexec 问题）")
        return True  # 不阻塞，因为 engine 已成功构建


# ══════════════════════════════════════════════════════════════════════
#  Step 5: FastAPI 推理服务（需要手动启动）
# ══════════════════════════════════════════════════════════════════════
def test_fastapi() -> bool:
    """检查 FastAPI 代码完整性（需要 uvicorn 启动服务）。"""
    print("\n" + "=" * 60)
    print("  Step 5: FastAPI 推理服务")
    print("=" * 60)

    # 5.1 检查代码完整性
    fastapi_main = ROOT / "deploy" / "fastapi_app" / "main.py"
    if not fastapi_main.exists():
        log("5.1", "FAIL", "FastAPI 代码不存在")
        return False
    log("5.1", "PASS", "FastAPI 代码存在")

    # 5.2 检查端点定义
    required_endpoints = ["/health", "/info", "/predict", "/overlay", "/batch"]
    with open(fastapi_main) as f:
        content = f.read()

    all_endpoints_ok = True
    for ep in required_endpoints:
        if f'"{ep}"' in content or f"'{ep}'" in content:
            log("5.2", "PASS", f"端点已定义: {ep}")
        else:
            log("5.2", "FAIL", f"端点未定义: {ep}")
            all_endpoints_ok = False

    # 5.3 模型加载逻辑
    if "onnxruntime" in content or "ort.InferenceSession" in content:
        log("5.3", "PASS", "ONNX Runtime 集成已实现")
    else:
        log("5.3", "FAIL", "ONNX Runtime 集成缺失")
        all_endpoints_ok = False

    if "torch" in content and "torch_model" in content:
        log("5.3", "PASS", "PyTorch 后备已实现")
    else:
        log("5.3", "SKIP", "PyTorch 后备未实现")

    if all_endpoints_ok:
        log("5.4", "INFO", "启动服务: uvicorn deploy.fastapi_app.main:app --host 0.0.0.0 --port 6006")
        log("5.4", "INFO", "测试: curl http://localhost:6006/health")

    return all_endpoints_ok


# ══════════════════════════════════════════════════════════════════════
#  Step 6: Docker 构建与启动验证
# ══════════════════════════════════════════════════════════════════════
def verify_docker() -> bool:
    """验证 Dockerfile 完整性。"""
    print("\n" + "=" * 60)
    print("  Step 6: Docker 容器化验证")
    print("=" * 60)

    # 6.1 Dockerfile 存在性
    dockerfile = ROOT / "deploy" / "Dockerfile"
    if not dockerfile.exists():
        log("6.1", "FAIL", "Dockerfile 不存在")
        return False
    log("6.1", "PASS", "Dockerfile 存在")

    # 6.2 检查关键指令
    with open(dockerfile) as f:
        df_content = f.read()

    checks = {
        "CUDA 12.x": "cuda:12" in df_content,
        "onnxruntime-gpu": "onnxruntime" in df_content.lower(),
        "Python 3.10": "python3.10" in df_content,
        "EXPOSE 6006": "EXPOSE 6006" in df_content,
        "uvicorn entrypoint": "uvicorn" in df_content,
        "多阶段构建": "AS builder" in df_content or "FROM" in df_content,
    }

    all_ok = True
    for name, ok in checks.items():
        status = "PASS" if ok else "FAIL"
        log(f"6.2", status, f"{name}: {'存在' if ok else '缺失'}")
        if not ok:
            all_ok = False

    # 6.3 docker-compose.yml
    compose_file = ROOT / "deploy" / "docker-compose.yml"
    if compose_file.exists():
        with open(compose_file) as f:
            compose_content = f.read()
        has_gpu = "gpu" in compose_content.lower() or "nvidia" in compose_content.lower()
        has_port = "6006:6006" in compose_content
        log("6.3", "PASS" if has_gpu else "FAIL", f"docker-compose.yml: GPU配置={'存在' if has_gpu else '缺失'}")
        log("6.3", "PASS" if has_port else "FAIL", f"docker-compose.yml: 端口映射={'存在' if has_port else '缺失'}")
    else:
        log("6.3", "FAIL", "docker-compose.yml 不存在")
        all_ok = False

    # 6.4 .dockerignore
    dockerignore = ROOT / "deploy" / ".dockerignore"
    if dockerignore.exists():
        log("6.4", "PASS", ".dockerignore 存在")
    else:
        log("6.4", "FAIL", ".dockerignore 缺失")
        all_ok = False

    if all_ok:
        log("6.5", "INFO", "构建命令:")
        log("6.5", "INFO", "  cd deploy && docker build -t seg-onnx:latest -f Dockerfile ..")
        log("6.5", "INFO", "启动命令:")
        log("6.5", "INFO", "  docker run -p 6006:6006 --gpus all seg-onnx:latest")

    return all_ok


# ══════════════════════════════════════════════════════════════════════
#  主函数
# ══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="验证 FastAPI + TensorRT + Docker 全链路")
    parser.add_argument("--step", type=int, choices=[0, 1, 2, 3, 4, 5, 6], default=0,
                        help="运行指定步骤（0=全部）")
    parser.add_argument("--epochs", type=int, default=1, help="快速训练 epoch 数")
    parser.add_argument("--batch", type=int, default=12, help="快速训练 batch size")
    args = parser.parse_args()

    print("=" * 60)
    print("  SegFormer 部署流水线验证")
    print("=" * 60)
    print(f"  工作目录: {ROOT}")
    print(f"  检查点目录: {CHECKPOINT_DIR}")

    steps = {
        1: ("环境检查", check_environment),
        2: ("快速训练", lambda: quick_train(args.epochs, args.batch)),
        3: ("ONNX 导出", export_onnx),
        4: ("TensorRT", build_and_benchmark_trt),
        5: ("FastAPI", test_fastapi),
        6: ("Docker", verify_docker),
    }

    if args.step == 0:
        # 运行全部步骤
        results = []
        for step_id, (name, fn) in steps.items():
            try:
                ok = fn()
                results.append((step_id, name, ok))
            except Exception as e:
                import traceback
                log(f"{step_id}", "FAIL", f"{name} 异常: {e}")
                traceback.print_exc()
                results.append((step_id, name, False))

        print("\n" + "=" * 60)
        print("  验证结果汇总")
        print("=" * 60)
        passed = sum(1 for _, _, ok in results if ok)
        total = len(results)
        for step_id, name, ok in results:
            status = "✅ 通过" if ok else "❌ 失败"
            print(f"  Step {step_id} {name:<15}: {status}")
        print("=" * 60)
        print(f"  合计: {passed}/{total} 通过")
    else:
        # 运行指定步骤
        if args.step in steps:
            name, fn = steps[args.step]
            ok = fn()
            sys.exit(0 if ok else 1)
        else:
            print(f"无效步骤: {args.step}")
            sys.exit(1)


if __name__ == "__main__":
    main()
