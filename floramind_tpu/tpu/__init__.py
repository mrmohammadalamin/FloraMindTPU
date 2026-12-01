"""
FloraMind TPU — Native PyTorch + TorchTPU (`torch_xla` PJRT) Model Suite,
Teacher-Student Distillation, Temporal Forecaster, XProf Profiler, and LiteRT Exporter.
"""

from floramind_tpu.tpu.dataset_generator import (
    DISEASE_TO_PRIMITIVES_MAP,
    FloraMindTemporalDataset,
    FloraMindVisionDataset,
    generate_demo_media_samples,
    get_primitive_target_vector,
    synthesize_plant_leaf_sample,
)
from floramind_tpu.tpu.device_manager import (
    STATIC_BATCH_BUCKETS,
    TPUDeviceManager,
    pad_to_static_bucket,
    unpad_from_static_bucket,
)
from floramind_tpu.tpu.models import (
    FloraMindLiteRTStudentNet,
    FloraMindMultiTaskVisionNet,
    FloraMindTemporalForecaster,
    FloraMindUniversalVisionNet,
    LiteRTExportWrapper,
    build_static_sequence_tensor,
    forecast_all_scenarios,
)
from floramind_tpu.tpu.profiler_and_export import (
    XProfTelemetryCollector,
    benchmark_model_latency,
    compute_file_sha256,
    count_parameters,
    export_student_to_litert,
    generate_full_tpu_sprint_benchmarks,
    get_xprof_context,
    start_xprof_server,
    verify_checkpoint_integrity,
)
from floramind_tpu.tpu.trainer import (
    FloraMindTPUTrainer,
    compute_lesion_iou,
    dice_plus_bce_lesion_loss,
)

__all__ = [
    "STATIC_BATCH_BUCKETS",
    "TPUDeviceManager",
    "pad_to_static_bucket",
    "unpad_from_static_bucket",
    "FloraMindUniversalVisionNet",
    "FloraMindMultiTaskVisionNet",
    "FloraMindLiteRTStudentNet",
    "LiteRTExportWrapper",
    "FloraMindTemporalForecaster",
    "build_static_sequence_tensor",
    "forecast_all_scenarios",
    "DISEASE_TO_PRIMITIVES_MAP",
    "get_primitive_target_vector",
    "synthesize_plant_leaf_sample",
    "generate_demo_media_samples",
    "FloraMindVisionDataset",
    "FloraMindTemporalDataset",
    "FloraMindTPUTrainer",
    "dice_plus_bce_lesion_loss",
    "compute_lesion_iou",
    "XProfTelemetryCollector",
    "start_xprof_server",
    "get_xprof_context",
    "compute_file_sha256",
    "verify_checkpoint_integrity",
    "count_parameters",
    "benchmark_model_latency",
    "export_student_to_litert",
    "generate_full_tpu_sprint_benchmarks",
]
