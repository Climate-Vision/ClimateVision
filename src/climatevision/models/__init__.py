"""
Deep learning models for forest segmentation and change detection
"""

from .unet import UNet, AttentionUNet, get_model
from .siamese import SiameseNetwork, EarlyFusion, SiameseUNet, get_change_model
from .benchmark import (
    ChangeDetectionEvaluator,
    ChangeDetectionMetrics,
    ModelProfile,
    SegmentationBenchmarkMetrics,
    SegmentationEvaluator,
    benchmark_change_suite,
    benchmark_segmentation_suite,
    format_benchmark_markdown,
    profile_change_model,
    profile_segmentation_model,
)
from .regression import (
    BiomassRegressor,
    RegressionMetrics,
    biomass_to_carbon,
    biomass_to_co2e,
    estimate_biomass_from_indices,
    evaluate_regression,
    serialize_metrics,
)

__all__ = [
    'UNet',
    'AttentionUNet',
    'get_model',
    'SiameseNetwork',
    'EarlyFusion',
    'SiameseUNet',
    'get_change_model',
    'SegmentationEvaluator',
    'SegmentationBenchmarkMetrics',
    'ChangeDetectionEvaluator',
    'ChangeDetectionMetrics',
    'ModelProfile',
    'profile_segmentation_model',
    'profile_change_model',
    'benchmark_segmentation_suite',
    'benchmark_change_suite',
    'format_benchmark_markdown',
    'BiomassRegressor',
    'RegressionMetrics',
    'biomass_to_carbon',
    'biomass_to_co2e',
    'estimate_biomass_from_indices',
    'evaluate_regression',
    'serialize_metrics',
]
