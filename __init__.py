# Copyright (c) Horizon Robotics. All rights reserved.
"""
LightStereo: Channel Boost Is All You Need for Efficient 2D Cost Aggregation

Horizon Plugin PyTorch implementation with quantization support.
"""

from .aggregation import (
    Aggregation,
    AttentionModule,
    InvertedResidualBlock,
    MobileV2Residual,
)
from .cost_volume import (
    CorrelationVolume,
    GroupCorrelationVolume,
)
from .lightstereo import (
    ContextUpsample,
    DisparityRegression,
    LightStereo,
    LightStereo_L,
    LightStereo_M,
    LightStereo_S,
)

__all__ = [
    # Main models
    'LightStereo',
    'LightStereo_S',
    'LightStereo_M',
    'LightStereo_L',
    
    # Core modules
    'CorrelationVolume',
    'GroupCorrelationVolume',
    'Aggregation',
    'AttentionModule',
    
    # Building blocks
    'InvertedResidualBlock',
    'MobileV2Residual',
    'DisparityRegression',
    'ContextUpsample',
]

__version__ = '1.0.0'
