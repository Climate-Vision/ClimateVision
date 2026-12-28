"""
Multi-class segmentation and bi-temporal change-detection benchmark suite.

Provides streaming, memory-bounded evaluators and standardized latency/parameter
profiling for all ClimateVision vision architectures (U-Net, Attention U-Net,
SiameseNetwork, EarlyFusion, and SiameseUNet) across binary and multi-class
environmental monitoring tasks (deforestation, arctic ice melting, flooding,
drought, and wildfire).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _binary_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Pure-PyTorch morphological binary dilation for a 2D boolean mask."""
    if radius <= 0 or not mask.any():
        return mask.astype(bool, copy=True)
    kernel = 2 * radius + 1
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None, :, :]
    dilated = F.max_pool2d(tensor, kernel_size=kernel, stride=1, padding=radius)
    return (dilated[0, 0].numpy() > 0.5)


def _extract_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel inner/outer boundary pixels of a 2D boolean mask."""
    if not mask.any() or mask.all():
        return np.zeros_like(mask, dtype=bool)
    dilated = _binary_dilate(mask, radius=1)
    eroded = ~_binary_dilate(~mask, radius=1)
    return np.logical_xor(dilated, eroded)


def _boundary_counts(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    tolerance: int = 2,
) -> Tuple[int, int, int, int]:
    """Return ``(matched_pred, total_pred, matched_target, total_target)`` boundary pixels."""
    pred_b = _extract_boundary(pred_mask)
    target_b = _extract_boundary(target_mask)

    total_pred = int(pred_b.sum())
    total_target = int(target_b.sum())
    if total_pred == 0 and total_target == 0:
        return 0, 0, 0, 0

    dilated_target = _binary_dilate(target_b, radius=tolerance)
    dilated_pred = _binary_dilate(pred_b, radius=tolerance)
    matched_pred = int(np.logical_and(pred_b, dilated_target).sum())
    matched_target = int(np.logical_and(target_b, dilated_pred).sum())
    return matched_pred, total_pred, matched_target, total_target


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _logits_or_probs_to_probs(tensor_or_arr: Any) -> np.ndarray:
    """Convert ``(N, C, H, W)`` logits or probabilities to probabilities."""
    arr = _to_numpy(tensor_or_arr).astype(np.float64)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D (N, C, H, W) array, got shape {arr.shape}")
    in_unit = arr.min() >= -1e-6 and arr.max() <= 1.0 + 1e-6
    col_sums = arr.sum(axis=1)
    if in_unit and np.allclose(col_sums, 1.0, atol=1e-4):
        return np.clip(arr, 0.0, 1.0)
    shifted = arr - arr.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


@dataclass
class SegmentationBenchmarkMetrics:
    """Comprehensive multi-class segmentation metrics."""

    mean_iou: float
    macro_f1: float
    pixel_accuracy: float
    cohen_kappa: float
    boundary_f1: float
    per_class_iou: dict[str, float]
    per_class_f1: dict[str, float]
    per_class_precision: dict[str, float]
    per_class_recall: dict[str, float]
    confusion_matrix: list[list[int]]
    total_pixels: int
    expected_calibration_error: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return {
            "mean_iou": self.mean_iou,
            "macro_f1": self.macro_f1,
            "pixel_accuracy": self.pixel_accuracy,
            "cohen_kappa": self.cohen_kappa,
            "boundary_f1": self.boundary_f1,
            "expected_calibration_error": self.expected_calibration_error,
            "per_class_iou": dict(self.per_class_iou),
            "per_class_f1": dict(self.per_class_f1),
            "per_class_precision": dict(self.per_class_precision),
            "per_class_recall": dict(self.per_class_recall),
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
            "total_pixels": self.total_pixels,
        }


class SegmentationEvaluator:
    """
    Streaming evaluator for binary and multi-class semantic segmentation.

    Accumulates pixel-level confusion matrices, foreground boundary overlaps,
    and optional confidence calibration bins across arbitrarily many batches
    without holding full prediction tensors in memory.

    Args:
        num_classes: Number of semantic classes (must be >= 2).
        class_names: Optional human-readable names for each class index.
        boundary_tolerance: Pixel dilation radius used for Boundary F1.
        n_calibration_bins: Number of reliability bins for ECE.
    """

    def __init__(
        self,
        num_classes: int = 2,
        class_names: Optional[Sequence[str]] = None,
        boundary_tolerance: int = 2,
        n_calibration_bins: int = 10,
    ) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        if class_names is not None and len(class_names) != num_classes:
            raise ValueError(
                f"Expected {num_classes} class_names, got {len(class_names)}"
            )
        if n_calibration_bins < 1:
            raise ValueError("n_calibration_bins must be >= 1")

        self.num_classes = num_classes
        self.class_names = (
            list(class_names)
            if class_names is not None
            else [f"class_{i}" for i in range(num_classes)]
        )
        self.boundary_tolerance = boundary_tolerance
        self.n_calibration_bins = n_calibration_bins
        self.reset()

    def reset(self) -> None:
        """Reset all accumulated statistics."""
        self._cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self._b_matched_pred = 0
        self._b_total_pred = 0
        self._b_matched_target = 0
        self._b_total_target = 0
        self._has_probs = False
        self._bin_counts = np.zeros(self.n_calibration_bins, dtype=np.int64)
        self._bin_conf_sum = np.zeros(self.n_calibration_bins, dtype=np.float64)
        self._bin_correct_sum = np.zeros(self.n_calibration_bins, dtype=np.float64)

    def _update_calibration(
        self, probs: np.ndarray, pred_idx: np.ndarray, target_idx: np.ndarray
    ) -> None:
        self._has_probs = True
        confidences = probs.max(axis=1).ravel()
        correct = (pred_idx == target_idx).astype(np.float64).ravel()
        bin_ids = np.minimum(
            (confidences * self.n_calibration_bins).astype(np.int64),
            self.n_calibration_bins - 1,
        )
        np.add.at(self._bin_counts, bin_ids, 1)
        np.add.at(self._bin_conf_sum, bin_ids, confidences)
        np.add.at(self._bin_correct_sum, bin_ids, correct)

    def _update_boundaries(
        self, pred_idx: np.ndarray, target_idx: np.ndarray
    ) -> None:
        for sample_pred, sample_target in zip(pred_idx, target_idx):
            for cls in range(1, self.num_classes):
                mp, tp, mt, tt = _boundary_counts(
                    sample_pred == cls,
                    sample_target == cls,
                    tolerance=self.boundary_tolerance,
                )
                self._b_matched_pred += mp
                self._b_total_pred += tp
                self._b_matched_target += mt
                self._b_total_target += tt

    def update(self, predictions: Any, targets: Any) -> None:
        """
        Update streaming metrics with a batch of predictions and ground truth.

        Args:
            predictions: Either ``(N, C, H, W)`` logits/probabilities or
                ``(N, H, W)`` / ``(H, W)`` integer class indices.
            targets: Ground-truth class indices ``(N, H, W)`` or ``(H, W)``.
        """
        target_arr = _to_numpy(targets).astype(np.int64)
        if target_arr.ndim == 2:
            target_arr = target_arr[np.newaxis, :, :]
        if target_arr.ndim != 3:
            raise ValueError(
                f"targets must have shape (H, W) or (N, H, W), got {target_arr.shape}"
            )

        pred_raw = _to_numpy(predictions)
        if pred_raw.ndim == 4:
            if pred_raw.shape[1] != self.num_classes:
                raise ValueError(
                    f"Expected {self.num_classes} channels, got {pred_raw.shape[1]}"
                )
            probs = _logits_or_probs_to_probs(pred_raw)
            pred_idx = np.argmax(probs, axis=1).astype(np.int64)
            if pred_idx.shape != target_arr.shape:
                raise ValueError(
                    f"Spatial/batch mismatch: pred {pred_idx.shape} vs target {target_arr.shape}"
                )
            self._update_calibration(probs, pred_idx, target_arr)
        else:
            pred_idx = pred_raw.astype(np.int64)
            if pred_idx.ndim == 2:
                pred_idx = pred_idx[np.newaxis, :, :]
            if pred_idx.shape != target_arr.shape:
                raise ValueError(
                    f"Shape mismatch: pred {pred_idx.shape} vs target {target_arr.shape}"
                )

        valid = (
            (target_arr >= 0)
            & (target_arr < self.num_classes)
            & (pred_idx >= 0)
            & (pred_idx < self.num_classes)
        )
        encoded = target_arr[valid] * self.num_classes + pred_idx[valid]
        counts = np.bincount(encoded, minlength=self.num_classes ** 2)
        self._cm += counts.reshape(self.num_classes, self.num_classes)
        self._update_boundaries(pred_idx, target_arr)

    def _compute_ece(self) -> Optional[float]:
        if not self._has_probs:
            return None
        total = int(self._bin_counts.sum())
        if total == 0:
            return 0.0
        ece = 0.0
        for count, conf_sum, corr_sum in zip(
            self._bin_counts, self._bin_conf_sum, self._bin_correct_sum
        ):
            if count > 0:
                ece += (count / total) * abs((corr_sum / count) - (conf_sum / count))
        return round(float(ece), 6)

    def compute(self) -> SegmentationBenchmarkMetrics:
        """Compute aggregate metrics over all accumulated batches."""
        total = int(self._cm.sum())
        if total == 0:
            raise ValueError("Cannot compute metrics before calling update().")

        per_class_iou: dict[str, float] = {}
        per_class_f1: dict[str, float] = {}
        per_class_precision: dict[str, float] = {}
        per_class_recall: dict[str, float] = {}
        active_ious: list[float] = []
        active_f1s: list[float] = []

        for idx, name in enumerate(self.class_names):
            tp = float(self._cm[idx, idx])
            fp = float(self._cm[:, idx].sum() - tp)
            fn = float(self._cm[idx, :].sum() - tp)
            union = tp + fp + fn

            prec = _safe_div(tp, tp + fp)
            rec = _safe_div(tp, tp + fn)
            f1 = _safe_div(2.0 * prec * rec, prec + rec)
            iou = _safe_div(tp, union)

            per_class_precision[name] = round(prec, 4)
            per_class_recall[name] = round(rec, 4)
            per_class_f1[name] = round(f1, 4)
            per_class_iou[name] = round(iou, 4)
            if union > 0:
                active_ious.append(iou)
                active_f1s.append(f1)

        diag = float(np.trace(self._cm))
        pixel_acc = _safe_div(diag, float(total))

        row_sums = self._cm.sum(axis=1).astype(np.float64)
        col_sums = self._cm.sum(axis=0).astype(np.float64)
        pe = float(np.dot(row_sums, col_sums)) / float(total * total)
        kappa = _safe_div(pixel_acc - pe, 1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0

        b_prec = _safe_div(float(self._b_matched_pred), float(self._b_total_pred))
        b_rec = _safe_div(float(self._b_matched_target), float(self._b_total_target))
        if self._b_total_pred == 0 and self._b_total_target == 0:
            boundary_f1 = 1.0
        else:
            boundary_f1 = _safe_div(2.0 * b_prec * b_rec, b_prec + b_rec)

        return SegmentationBenchmarkMetrics(
            mean_iou=round(float(np.mean(active_ious)) if active_ious else 0.0, 4),
            macro_f1=round(float(np.mean(active_f1s)) if active_f1s else 0.0, 4),
            pixel_accuracy=round(pixel_acc, 4),
            cohen_kappa=round(kappa, 4),
            boundary_f1=round(boundary_f1, 4),
            per_class_iou=per_class_iou,
            per_class_f1=per_class_f1,
            per_class_precision=per_class_precision,
            per_class_recall=per_class_recall,
            confusion_matrix=self._cm.tolist(),
            total_pixels=total,
            expected_calibration_error=self._compute_ece(),
        )


@dataclass
class ChangeDetectionMetrics:
    """Bi-temporal change detection evaluation metrics."""

    change_iou: float
    change_f1: float
    precision: float
    recall: float
    overall_accuracy: float
    cohen_kappa: float
    false_alarm_rate: float
    missed_detection_rate: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize change metrics to a JSON-compatible dictionary."""
        return {
            "change_iou": self.change_iou,
            "change_f1": self.change_f1,
            "precision": self.precision,
            "recall": self.recall,
            "overall_accuracy": self.overall_accuracy,
            "cohen_kappa": self.cohen_kappa,
            "false_alarm_rate": self.false_alarm_rate,
            "missed_detection_rate": self.missed_detection_rate,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_negatives": self.true_negatives,
        }


class ChangeDetectionEvaluator:
    """Streaming evaluator for binary bi-temporal change detection."""

    def __init__(self, threshold: float = 0.5) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        """Reset confusion counters."""
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(self, predictions: Any, targets: Any) -> None:
        """
        Accumulate predictions against binary ground-truth change masks.

        Args:
            predictions: ``(N, 2, H, W)`` logits/probabilities, ``(N, H, W)``
                binary mask or change probabilities, or ``(H, W)`` binary mask.
            targets: Binary ground-truth change mask (0 = no-change, 1 = change).
        """
        target_arr = (_to_numpy(targets) > 0).astype(np.int64)
        if target_arr.ndim == 2:
            target_arr = target_arr[np.newaxis, :, :]

        pred_raw = _to_numpy(predictions)
        if pred_raw.ndim == 4:
            probs = _logits_or_probs_to_probs(pred_raw)
            pred_bin = (probs[:, 1, :, :] > self.threshold).astype(np.int64)
        else:
            if pred_raw.ndim == 2:
                pred_raw = pred_raw[np.newaxis, :, :]
            if np.issubdtype(pred_raw.dtype, np.floating):
                pred_bin = (pred_raw > self.threshold).astype(np.int64)
            else:
                pred_bin = (pred_raw > 0).astype(np.int64)

        if pred_bin.shape != target_arr.shape:
            raise ValueError(
                f"Shape mismatch: pred {pred_bin.shape} vs target {target_arr.shape}"
            )

        self.tp += int(np.logical_and(pred_bin == 1, target_arr == 1).sum())
        self.fp += int(np.logical_and(pred_bin == 1, target_arr == 0).sum())
        self.fn += int(np.logical_and(pred_bin == 0, target_arr == 1).sum())
        self.tn += int(np.logical_and(pred_bin == 0, target_arr == 0).sum())

    def compute(self) -> ChangeDetectionMetrics:
        """Compute aggregate change-detection metrics."""
        total = self.tp + self.fp + self.fn + self.tn
        if total == 0:
            raise ValueError("Cannot compute metrics before calling update().")

        precision = _safe_div(float(self.tp), float(self.tp + self.fp))
        recall = _safe_div(float(self.tp), float(self.tp + self.fn))
        f1 = _safe_div(2.0 * precision * recall, precision + recall)
        iou = _safe_div(float(self.tp), float(self.tp + self.fp + self.fn))
        acc = _safe_div(float(self.tp + self.tn), float(total))
        far = _safe_div(float(self.fp), float(self.fp + self.tn))
        mdr = _safe_div(float(self.fn), float(self.tp + self.fn))

        pe = float(
            (self.tp + self.fp) * (self.tp + self.fn)
            + (self.fn + self.tn) * (self.fp + self.tn)
        ) / float(total * total)
        kappa = _safe_div(acc - pe, 1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0

        return ChangeDetectionMetrics(
            change_iou=round(iou, 4),
            change_f1=round(f1, 4),
            precision=round(precision, 4),
            recall=round(recall, 4),
            overall_accuracy=round(acc, 4),
            cohen_kappa=round(kappa, 4),
            false_alarm_rate=round(far, 4),
            missed_detection_rate=round(mdr, 4),
            true_positives=self.tp,
            false_positives=self.fp,
            false_negatives=self.fn,
            true_negatives=self.tn,
        )


@dataclass
class ModelProfile:
    """Standardized parameter, size, latency, and optional accuracy profile."""

    model_name: str
    task: str
    in_channels: int
    num_classes: int
    image_size: Tuple[int, int]
    device: str
    total_params: int
    trainable_params: int
    model_size_mb: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    throughput_tiles_per_sec: float
    accuracy_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-compatible dictionary."""
        return {
            "model_name": self.model_name,
            "task": self.task,
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "image_size": list(self.image_size),
            "device": self.device,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "model_size_mb": self.model_size_mb,
            "mean_latency_ms": self.mean_latency_ms,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "throughput_tiles_per_sec": self.throughput_tiles_per_sec,
            "accuracy_metrics": dict(self.accuracy_metrics),
        }


def _count_parameters(model: nn.Module) -> Tuple[int, int, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    size_mb = (param_bytes + buffer_bytes) / (1024.0 * 1024.0)
    return total, trainable, round(size_mb, 3)


def _measure_latencies(
    forward_fn: Callable[[], torch.Tensor],
    warmup: int,
    runs: int,
) -> Tuple[float, float, float, float]:
    if runs < 1:
        raise ValueError("runs must be >= 1")
    with torch.no_grad():
        for _ in range(max(warmup, 0)):
            forward_fn()
        latencies_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            forward_fn()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    throughput = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return (
        round(mean_ms, 3),
        round(p50_ms, 3),
        round(p95_ms, 3),
        round(throughput, 2),
    )


def profile_segmentation_model(
    model: nn.Module,
    model_name: str,
    *,
    in_channels: int = 4,
    num_classes: int = 2,
    image_size: Tuple[int, int] = (256, 256),
    batch_size: int = 1,
    warmup: int = 2,
    runs: int = 5,
    device: str = "cpu",
    eval_batches: Optional[Iterable[Tuple[torch.Tensor, torch.Tensor]]] = None,
    class_names: Optional[Sequence[str]] = None,
) -> ModelProfile:
    """
    Profile a semantic segmentation model's size, latency, and optional accuracy.
    """
    dev = torch.device(device)
    model = model.to(dev).eval()
    dummy = torch.zeros(batch_size, in_channels, image_size[0], image_size[1], device=dev)

    total_params, trainable_params, size_mb = _count_parameters(model)
    mean_ms, p50_ms, p95_ms, tps = _measure_latencies(
        lambda: model(dummy), warmup=warmup, runs=runs
    )

    acc_dict: dict[str, Any] = {}
    if eval_batches is not None:
        evaluator = SegmentationEvaluator(
            num_classes=num_classes, class_names=class_names
        )
        with torch.no_grad():
            for images, masks in eval_batches:
                logits = model(images.to(dev))
                evaluator.update(logits, masks)
        acc_dict = evaluator.compute().to_dict()

    return ModelProfile(
        model_name=model_name,
        task="segmentation",
        in_channels=in_channels,
        num_classes=num_classes,
        image_size=image_size,
        device=str(dev),
        total_params=total_params,
        trainable_params=trainable_params,
        model_size_mb=size_mb,
        mean_latency_ms=mean_ms,
        p50_latency_ms=p50_ms,
        p95_latency_ms=p95_ms,
        throughput_tiles_per_sec=round(tps * batch_size, 2),
        accuracy_metrics=acc_dict,
    )


def profile_change_model(
    model: nn.Module,
    model_name: str,
    *,
    in_channels: int = 4,
    num_classes: int = 2,
    image_size: Tuple[int, int] = (256, 256),
    batch_size: int = 1,
    warmup: int = 2,
    runs: int = 5,
    device: str = "cpu",
    eval_batches: Optional[
        Iterable[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ] = None,
) -> ModelProfile:
    """
    Profile a bi-temporal change-detection model's size, latency, and accuracy.
    """
    dev = torch.device(device)
    model = model.to(dev).eval()
    before = torch.zeros(
        batch_size, in_channels, image_size[0], image_size[1], device=dev
    )
    after = torch.zeros(
        batch_size, in_channels, image_size[0], image_size[1], device=dev
    )

    total_params, trainable_params, size_mb = _count_parameters(model)
    mean_ms, p50_ms, p95_ms, tps = _measure_latencies(
        lambda: model(before, after), warmup=warmup, runs=runs
    )

    acc_dict: dict[str, Any] = {}
    if eval_batches is not None:
        evaluator = ChangeDetectionEvaluator()
        with torch.no_grad():
            for img_before, img_after, target in eval_batches:
                logits = model(img_before.to(dev), img_after.to(dev))
                evaluator.update(logits, target)
        acc_dict = evaluator.compute().to_dict()

    return ModelProfile(
        model_name=model_name,
        task="change_detection",
        in_channels=in_channels,
        num_classes=num_classes,
        image_size=image_size,
        device=str(dev),
        total_params=total_params,
        trainable_params=trainable_params,
        model_size_mb=size_mb,
        mean_latency_ms=mean_ms,
        p50_latency_ms=p50_ms,
        p95_latency_ms=p95_ms,
        throughput_tiles_per_sec=round(tps * batch_size, 2),
        accuracy_metrics=acc_dict,
    )


def benchmark_segmentation_suite(
    models: Mapping[str, nn.Module],
    **profile_kwargs: Any,
) -> list[ModelProfile]:
    """Benchmark a mapping of ``{name: model}`` segmentation architectures."""
    return [
        profile_segmentation_model(model, name, **profile_kwargs)
        for name, model in models.items()
    ]


def benchmark_change_suite(
    models: Mapping[str, nn.Module],
    **profile_kwargs: Any,
) -> list[ModelProfile]:
    """Benchmark a mapping of ``{name: model}`` change-detection architectures."""
    return [
        profile_change_model(model, name, **profile_kwargs)
        for name, model in models.items()
    ]


def format_benchmark_markdown(profiles: Sequence[ModelProfile]) -> str:
    """Format a list of :class:`ModelProfile` objects as a Markdown table."""
    header = (
        "| Model | Task | Params | Size (MB) | Mean (ms) | P95 (ms) | Tiles/s |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for p in profiles:
        rows.append(
            f"| `{p.model_name}` | {p.task} | {p.total_params:,} | "
            f"{p.model_size_mb:.2f} | {p.mean_latency_ms:.2f} | "
            f"{p.p95_latency_ms:.2f} | {p.throughput_tiles_per_sec:.2f} |"
        )
    return "\n".join(rows)
