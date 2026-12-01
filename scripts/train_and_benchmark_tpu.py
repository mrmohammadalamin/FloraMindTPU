#!/usr/bin/env python3
"""
Executable TorchTPU Training, Teacher-Student Distillation, LiteRT Export,
and Cloud TPU (`v5e` / `v6e Trillium`) Benchmark Observatory CLI for FloraMind TPU.

Usage:
    python scripts/train_and_benchmark_tpu.py --epochs 3 --batch-size 16 --samples 64
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from floramind_tpu.config import BENCHMARKS_DIR, CHECKPOINTS_DIR, DEMO_MEDIA_DIR, LITERT_DIR
from floramind_tpu.tpu.dataset_generator import generate_demo_media_samples
from floramind_tpu.tpu.device_manager import TPUDeviceManager
from floramind_tpu.tpu.profiler_and_export import start_xprof_server
from floramind_tpu.tpu.trainer import FloraMindTPUTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FloraMind TPU — End-to-End TorchTPU Training, Distillation & LiteRT Benchmark Pipeline"
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs per stage (default: 3)")
    parser.add_argument("--batch-size", type=int, default=16, help="Static batch size per step (default: 16)")
    parser.add_argument("--samples", type=int, default=32, help="Synthetic/seed dataset size (default: 32)")
    parser.add_argument("--xprof-port", type=int, default=9012, help="XProf trace server port (default: 9012)")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 mixed precision")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()

    xprof_info = start_xprof_server(port=args.xprof_port)
    dev_mgr = TPUDeviceManager(prefer_bf16=not args.no_bf16)

    print("=" * 78)
    print("FloraMind TPU — TorchTPU Training, Distillation & LiteRT Benchmark Pipeline")
    print("=" * 78)
    print(f"Active Device      : {dev_mgr.device} ({dev_mgr.device_type_label})")
    print(f"Precision Mode     : {dev_mgr.precision_mode}")
    print(f"XProf Server       : {xprof_info['backend']} (port {xprof_info['port']})")
    print(f"Static Image Shape : ({args.batch_size}, 3, 224, 224)")

    demo_files = generate_demo_media_samples(output_dir=DEMO_MEDIA_DIR)
    print(f"Generated {len(demo_files)} canonical demo media presets in {DEMO_MEDIA_DIR}")

    trainer = FloraMindTPUTrainer(
        device_manager=dev_mgr,
        checkpoints_dir=CHECKPOINTS_DIR,
        prefer_bf16=not args.no_bf16,
    )

    report = trainer.run_full_training_pipeline(
        epochs_teacher=args.epochs,
        epochs_student=args.epochs,
        epochs_temporal=args.epochs,
        batch_size=args.batch_size,
        num_samples=args.samples,
    )

    elapsed_s = time.perf_counter() - t0
    benchmark_json_path = BENCHMARKS_DIR / "tpu_sprint_benchmarks.json"

    t_metrics = report["training_benchmarks"]["teacher_vision_model"]
    s_metrics = report["training_benchmarks"]["student_distillation"]
    f_metrics = report["training_benchmarks"]["temporal_forecaster"]
    litert_info = report["litert_edge_bundle"]

    print("-" * 78)
    print(
        f"[1/4] Teacher Vision Model  : {t_metrics['throughput_img_per_sec']:.1f} img/s | "
        f"Top-1={t_metrics['top1_acc']:.1f}% | IoU={t_metrics['lesion_iou']:.3f} | "
        f"Recompiles={t_metrics['recompilations_count']}"
    )
    print(
        f"[2/4] Student Distillation  : {s_metrics['throughput_img_per_sec']:.1f} img/s | "
        f"Agreement={s_metrics.get('teacher_agreement_pct', 100.0):.1f}% | "
        f"Loss={s_metrics['final_loss']:.4f}"
    )
    print(
        f"[3/4] Temporal Forecaster   : {f_metrics['throughput_seq_per_sec']:.1f} seq/s | "
        f"Temporal MAE={f_metrics['temporal_mae']:.2f}"
    )
    print(
        f"[4/4] LiteRT Edge Export    : Backend={litert_info['export_backend']} | "
        f"Reduction={litert_info['model_compression']['parameter_reduction_ratio']} | "
        f"Dir={LITERT_DIR}"
    )
    print("-" * 78)
    print(f"Saved TPU Sprint Observatory report -> {benchmark_json_path}")
    print(f"Completed full pipeline in {elapsed_s:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
