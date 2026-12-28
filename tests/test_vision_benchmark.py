"""Tests for the multi-class segmentation and change-detection benchmark suite."""

import json

import numpy as np
import pytest
import torch

from climatevision.models import (
    AttentionUNet,
    ChangeDetectionEvaluator,
    SegmentationEvaluator,
    SiameseUNet,
    UNet,
    benchmark_change_suite,
    benchmark_segmentation_suite,
    format_benchmark_markdown,
    profile_change_model,
    profile_segmentation_model,
)


def test_segmentation_evaluator_multiclass_perfect() -> None:
    """Perfect 3-class predictions (e.g. flooding / ice melting) should score 1.0."""
    target = np.zeros((2, 16, 16), dtype=np.int64)
    target[:, 4:12, 4:12] = 1
    target[:, 6:10, 6:10] = 2

    ev = SegmentationEvaluator(
        num_classes=3, class_names=["dry_land", "permanent_water", "flooded"]
    )
    ev.update(target, target)
    metrics = ev.compute()

    assert metrics.mean_iou == pytest.approx(1.0)
    assert metrics.macro_f1 == pytest.approx(1.0)
    assert metrics.pixel_accuracy == pytest.approx(1.0)
    assert metrics.cohen_kappa == pytest.approx(1.0)
    assert metrics.boundary_f1 == pytest.approx(1.0)
    assert metrics.expected_calibration_error is None
    assert metrics.per_class_iou == {
        "dry_land": 1.0,
        "permanent_water": 1.0,
        "flooded": 1.0,
    }
    # Ensure JSON serializability
    parsed = json.loads(json.dumps(metrics.to_dict()))
    assert parsed["total_pixels"] == 2 * 16 * 16


def test_segmentation_evaluator_streaming_matches_single_batch() -> None:
    """Streaming batch updates must match evaluating all tiles together."""
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(4, 3, 16, 16)).astype(np.float32)
    targets = rng.integers(0, 3, size=(4, 16, 16), dtype=np.int64)

    full = SegmentationEvaluator(num_classes=3)
    full.update(logits, targets)
    m_full = full.compute()

    stream = SegmentationEvaluator(num_classes=3)
    stream.update(logits[:2], targets[:2])
    stream.update(logits[2:], targets[2:])
    m_stream = stream.compute()

    assert m_stream.mean_iou == m_full.mean_iou
    assert m_stream.macro_f1 == m_full.macro_f1
    assert m_stream.pixel_accuracy == m_full.pixel_accuracy
    assert m_stream.cohen_kappa == m_full.cohen_kappa
    assert m_stream.boundary_f1 == m_full.boundary_f1
    assert m_stream.expected_calibration_error == m_full.expected_calibration_error
    assert m_stream.confusion_matrix == m_full.confusion_matrix


def test_segmentation_evaluator_boundary_f1_penalizes_edge_shift() -> None:
    """Shifting a foreground mask beyond tolerance should reduce Boundary F1."""
    target = np.zeros((1, 32, 32), dtype=np.int64)
    target[0, 6:18, 6:18] = 1

    near_shift = np.zeros((1, 32, 32), dtype=np.int64)
    near_shift[0, 7:19, 6:18] = 1  # 1 px shift (within tolerance=2)

    far_shift = np.zeros((1, 32, 32), dtype=np.int64)
    far_shift[0, 14:26, 14:26] = 1  # 8 px shift (outside tolerance=2)

    ev_near = SegmentationEvaluator(num_classes=2, boundary_tolerance=2)
    ev_near.update(near_shift, target)
    ev_far = SegmentationEvaluator(num_classes=2, boundary_tolerance=2)
    ev_far.update(far_shift, target)

    assert ev_near.compute().boundary_f1 > ev_far.compute().boundary_f1
    assert ev_near.compute().boundary_f1 == pytest.approx(1.0)


def test_segmentation_evaluator_ece_detects_overconfidence() -> None:
    """Confidently wrong logits should yield high ECE; confident right logits low ECE."""
    target = np.zeros((1, 8, 8), dtype=np.int64)
    target[0, :4, :] = 1

    # Confidently correct probabilities
    good_probs = np.zeros((1, 2, 8, 8), dtype=np.float32)
    good_probs[0, 1, :4, :] = 0.99
    good_probs[0, 0, :4, :] = 0.01
    good_probs[0, 0, 4:, :] = 0.99
    good_probs[0, 1, 4:, :] = 0.01

    # Confidently wrong probabilities
    bad_probs = 1.0 - good_probs

    ev_good = SegmentationEvaluator(num_classes=2)
    ev_good.update(good_probs, target)
    ev_bad = SegmentationEvaluator(num_classes=2)
    ev_bad.update(bad_probs, target)

    ece_good = ev_good.compute().expected_calibration_error
    ece_bad = ev_bad.compute().expected_calibration_error
    assert ece_good is not None and ece_bad is not None
    assert ece_good < 0.02
    assert ece_bad > 0.95


def test_segmentation_evaluator_validation_errors() -> None:
    """Invalid initialization or mismatched shapes should raise ValueError."""
    with pytest.raises(ValueError, match="num_classes"):
        SegmentationEvaluator(num_classes=1)
    with pytest.raises(ValueError, match="class_names"):
        SegmentationEvaluator(num_classes=3, class_names=["a", "b"])

    ev = SegmentationEvaluator(num_classes=2)
    with pytest.raises(ValueError, match="before calling update"):
        ev.compute()
    with pytest.raises(ValueError, match="Expected 2 channels"):
        ev.update(np.zeros((1, 3, 8, 8)), np.zeros((1, 8, 8), dtype=np.int64))


def test_change_detection_evaluator_exact_metrics() -> None:
    """ChangeDetectionEvaluator should compute exact TP/FP/FN/TN, IoU, F1, FAR, MDR."""
    target = np.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.int64)  # 4 neg, 4 pos
    pred = np.array([[0, 1, 1, 1], [0, 0, 0, 1]], dtype=np.int64)  # TP=3, FP=1, FN=1, TN=3

    ev = ChangeDetectionEvaluator()
    ev.update(pred, target)
    m = ev.compute()

    assert (m.true_positives, m.false_positives, m.false_negatives, m.true_negatives) == (
        3,
        1,
        1,
        3,
    )
    assert m.precision == pytest.approx(0.75)
    assert m.recall == pytest.approx(0.75)
    assert m.change_f1 == pytest.approx(0.75)
    assert m.change_iou == pytest.approx(0.6)
    assert m.overall_accuracy == pytest.approx(0.75)
    assert m.false_alarm_rate == pytest.approx(0.25)
    assert m.missed_detection_rate == pytest.approx(0.25)
    assert m.cohen_kappa == pytest.approx(0.5)


def test_change_detection_evaluator_accepts_logits_and_threshold() -> None:
    """Higher threshold should reduce positives from 4D logits."""
    logits = torch.zeros(1, 2, 4, 4)
    logits[:, 1, :, :] = 0.6  # softmax prob for class 1 ~= 0.6457
    target = torch.ones(1, 4, 4, dtype=torch.long)

    ev_low = ChangeDetectionEvaluator(threshold=0.5)
    ev_low.update(logits, target)
    ev_high = ChangeDetectionEvaluator(threshold=0.8)
    ev_high.update(logits, target)

    assert ev_low.compute().recall == pytest.approx(1.0)
    assert ev_high.compute().recall == pytest.approx(0.0)


def test_profile_and_benchmark_segmentation_suite() -> None:
    """Benchmarking UNet and AttentionUNet should produce profiles and Markdown."""
    images = torch.randn(2, 4, 32, 32)
    masks = torch.randint(0, 2, (2, 32, 32))

    profiles = benchmark_segmentation_suite(
        {
            "unet": UNet(n_channels=4, n_classes=2),
            "attention_unet": AttentionUNet(n_channels=4, n_classes=2, bilinear=True),
        },
        in_channels=4,
        num_classes=2,
        image_size=(32, 32),
        warmup=1,
        runs=2,
        eval_batches=[(images, masks)],
        class_names=["non_forest", "forest"],
    )
    assert len(profiles) == 2
    for p in profiles:
        assert p.total_params > 0
        assert p.model_size_mb > 0
        assert p.mean_latency_ms > 0
        assert p.throughput_tiles_per_sec > 0
        assert "mean_iou" in p.accuracy_metrics
        assert "boundary_f1" in p.accuracy_metrics
        assert "expected_calibration_error" in p.accuracy_metrics
        json.dumps(p.to_dict())

    md = format_benchmark_markdown(profiles)
    assert "`unet`" in md and "`attention_unet`" in md


def test_profile_and_benchmark_change_suite() -> None:
    """Benchmarking SiameseUNet diff vs conc should measure latency and change metrics."""
    before = torch.randn(2, 4, 32, 32)
    after = torch.randn(2, 4, 32, 32)
    target = torch.randint(0, 2, (2, 32, 32))

    profiles = benchmark_change_suite(
        {
            "siamese_unet_diff": SiameseUNet(
                in_channels=4, fusion="diff", base_channels=16
            ),
            "siamese_unet_conc": SiameseUNet(
                in_channels=4, fusion="conc", base_channels=16
            ),
        },
        in_channels=4,
        image_size=(32, 32),
        warmup=1,
        runs=2,
        eval_batches=[(before, after, target)],
    )
    assert len(profiles) == 2
    diff_profile, conc_profile = profiles
    assert conc_profile.total_params > diff_profile.total_params
    assert "change_f1" in diff_profile.accuracy_metrics
    assert "change_iou" in conc_profile.accuracy_metrics

    single = profile_change_model(
        SiameseUNet(in_channels=4, fusion="diff", base_channels=16),
        "single_diff",
        in_channels=4,
        image_size=(32, 32),
        warmup=0,
        runs=1,
    )
    assert single.task == "change_detection"
    assert single.accuracy_metrics == {}

    seg_single = profile_segmentation_model(
        UNet(n_channels=4, n_classes=2),
        "single_unet",
        in_channels=4,
        num_classes=2,
        image_size=(32, 32),
        warmup=0,
        runs=1,
    )
    assert seg_single.task == "segmentation"
