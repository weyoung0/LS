# Copyright (c) Horizon Robotics. All rights reserved.
"""
LightStereo: Channel Boost Is All You Need for Efficient 2D Cost Aggregation

Horizon Plugin PyTorch implementation with quantization support.
"""

from typing import Dict, List, Optional

import horizon_plugin_pytorch as hpp
import torch
import torch.nn as nn
import torch.nn.functional as F
from horizon_plugin_pytorch.quantization import QuantStub
from torch import Tensor
from torch.quantization import DeQuantStub

from hat.models.base_modules.conv_module import (
    ConvModule2d,
    ConvTransposeModule2d,
)
from hat.registry import OBJECT_REGISTRY
from hat.utils.model_helpers import fx_wrap

from .aggregation import Aggregation, MobileV2Residual
from .cost_volume import CorrelationVolume

__all__ = [
    "LightStereo",
    "LightStereo_S",
    "LightStereo_M",
    "LightStereo_L",
    "DisparityRegression",
    "ContextUpsample",
]


@OBJECT_REGISTRY.register
class DisparityRegression(nn.Module):
    """
    Disparity Regression using softmax and weighted sum.
    
    Uses quantization-friendly operators.
    
    Args:
        max_disp: Maximum disparity value at cost volume resolution.
    """

    def __init__(
        self,
        max_disp: int = 48,
    ):
        super(DisparityRegression, self).__init__()
        self.max_disp = max_disp
        
        # Disparity values as parameter
        self.disp_values = nn.Parameter(
            torch.arange(0, max_disp, dtype=torch.float32).view(1, max_disp, 1, 1),
            requires_grad=False,
        )
        
        # Softmax with quantization-friendly settings
        self.softmax = nn.Softmax(dim=1)
        self.softmax.min_sub_out = -12.0
        
        # Quantized operations
        self.quant_dispvalue = QuantStub()
        self.disp_mul_op = hpp.nn.quantized.FloatFunctional()
        self.disp_sum_op = hpp.nn.quantized.FloatFunctional()
        
        self.dequant = DeQuantStub()

    @fx_wrap()
    def _regression(self, prob: Tensor) -> Tensor:
        """
        Weighted sum of disparity values.
        
        Args:
            prob: Probability distribution [B, max_disp, H, W]
        
        Returns:
            disp: Predicted disparity [B, 1, H, W]
        """
        # Quantize disparity values
        disp_values = self.quant_dispvalue(self.disp_values)
        
        # Weighted multiplication
        weighted = self.disp_mul_op.mul(prob, disp_values)
        
        # Sum over disparity dimension
        disp = self.disp_sum_op.sum(weighted, dim=1, keepdim=True)
        
        return disp

    def forward(self, cost: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            cost: Cost volume [B, max_disp, H, W]
        
        Returns:
            disp: Predicted disparity [B, 1, H, W]
        """
        # Softmax to get probability distribution
        prob = self.softmax(cost)
        
        # Weighted sum regression
        disp = self._regression(prob)
        
        return self.dequant(disp)

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        from hat.utils import qconfig_manager
        from horizon_plugin_pytorch.dtype import qint16

        self.qconfig = qconfig_manager.get_default_qat_qconfig()
        
        # Use qint16 for disparity regression
        self.quant_dispvalue.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )
        
        self.disp_mul_op.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )
        
        self.disp_sum_op.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )
        
        self.softmax.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )


@OBJECT_REGISTRY.register
class ContextUpsample(nn.Module):
    """
    Context-aware upsampling using learned upsampling weights.
    
    Uses 3x3 neighborhood for 4x upsampling.
    
    Args:
        up_scale: Upsampling factor (default 4).
    """

    def __init__(
        self,
        up_scale: int = 4,
    ):
        super(ContextUpsample, self).__init__()
        self.up_scale = up_scale
        
        # Unfold operation using conv
        self.unfold_conv = nn.Conv2d(
            in_channels=1,
            out_channels=9,  # 3x3 neighborhood
            kernel_size=3,
            stride=1,
            bias=False,
        )
        self.unfold_pad = nn.ZeroPad2d(padding=(1, 0, 1, 0))
        self._init_unfold_weights()
        
        # Softmax for upsampling weights
        self.softmax = nn.Softmax(dim=1)
        self.softmax.min_sub_out = -12.0
        
        # Quantized operations
        self.mul_sum_op = hpp.nn.quantized.FloatFunctional()
        
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

    def _init_unfold_weights(self):
        """Initialize unfold convolution weights."""
        weight_new = torch.zeros(self.unfold_conv.weight.size())
        
        # Initialize weights to extract 3x3 patches
        for i in range(9):
            wx = i % 3
            wy = i // 3
            weight_new[i, 0, wy, wx] = 1.0
        
        self.unfold_conv.weight = nn.Parameter(weight_new, requires_grad=False)

    @fx_wrap()
    def _upsample(
        self, 
        disp_low: Tensor, 
        spx_pred: Tensor
    ) -> Tensor:
        """
        Context-aware upsampling.
        
        Args:
            disp_low: Low-resolution disparity [B, 1, H//4, W//4]
            spx_pred: Upsampling weights [B, 9, H, W]
        
        Returns:
            disp_high: High-resolution disparity [B, 1, H, W]
        """
        B, _, H_low, W_low = disp_low.shape
        _, _, H_high, W_high = spx_pred.shape
        
        # Unfold disp_low to get 3x3 neighborhoods
        disp_padded = self.unfold_pad(disp_low)
        disp_unfold = self.unfold_conv(disp_padded)  # [B, 9, H_low, W_low]
        
        # Upsample unfolded disparity to high resolution
        disp_unfold_up = F.interpolate(
            disp_unfold, 
            size=(H_high, W_high), 
            mode='nearest'
        )
        
        # Weighted sum: disp_high = sum(spx_pred[i] * disp_unfold_up[i])
        weighted = self.mul_sum_op.mul(spx_pred, disp_unfold_up)
        disp_high = self.mul_sum_op.sum(weighted, dim=1, keepdim=True)
        
        return disp_high

    def forward(
        self, 
        disp_low: Tensor, 
        spx_pred: Tensor
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            disp_low: Low-resolution disparity [B, 1, H//4, W//4]
            spx_pred: Upsampling weights [B, 9, H, W]
        
        Returns:
            disp_high: High-resolution disparity [B, 1, H, W]
        """
        disp_low = self.quant(disp_low)
        spx_pred = self.quant(spx_pred)
        
        # Apply softmax to weights
        spx_pred = self.softmax(spx_pred)
        
        # Upsample
        disp_high = self._upsample(disp_low, spx_pred)
        
        return self.dequant(disp_high)

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        from hat.utils import qconfig_manager
        from horizon_plugin_pytorch.dtype import qint16

        self.qconfig = qconfig_manager.get_default_qat_qconfig()
        
        # Unfold conv weights are fixed
        self.unfold_conv.qconfig = qconfig_manager.get_qconfig(
            activation_fake_quant=None,
            activation_qat_observer=None,
            activation_qat_qkwargs=None,
            activation_calibration_observer=None,
            activation_calibration_qkwargs=None,
        )
        
        self.mul_sum_op.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )
        
        self.softmax.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )

    def fix_weight_qscale(self) -> None:
        """Fix the qscale of unfold conv weight during calibration."""
        if hasattr(self.unfold_conv, 'weight_fake_quant'):
            self.unfold_conv.weight_fake_quant.disable_observer()
            self.unfold_conv.weight_fake_quant.set_qparams(
                torch.ones(self.unfold_conv.weight.shape[0])
            )


@OBJECT_REGISTRY.register
class LightStereo(nn.Module):
    """
    LightStereo Network for Stereo Matching (Horizon Version).
    
    Args:
        max_disp: Maximum disparity at full resolution (default 192).
        left_att: Whether to use MSCA attention.
        aggregation_blocks: List of block counts [stage0, stage1, stage2].
        expanse_ratio: Expansion ratio for channel boost.
        backbone_channels: List of backbone output channels.
        bn_kwargs: Dict for BN layer configuration.
    """

    def __init__(
        self,
        max_disp: int = 192,
        left_att: bool = True,
        aggregation_blocks: List[int] = [4, 8, 16],
        expanse_ratio: int = 4,
        backbone_channels: List[int] = [128, 128, 128],
        bn_kwargs: Optional[dict] = None,
    ):
        super(LightStereo, self).__init__()
        
        if bn_kwargs is None:
            bn_kwargs = {}
        
        self.max_disp = max_disp
        self.left_att = left_att
        
        # Cost volume resolution is 1/4 of full resolution
        self.disp_downsample = max_disp // 4
        
        # 1. Cost Volume Construction
        self.cost_volume = CorrelationVolume(max_disp=self.disp_downsample)
        
        # 2. Cost Aggregation
        self.cost_agg = Aggregation(
            in_channels=self.disp_downsample,
            left_att=left_att,
            blocks=aggregation_blocks,
            expanse_ratio=expanse_ratio,
            backbone_channels=backbone_channels,
            bn_kwargs=bn_kwargs,
        )
        
        # 3. Disparity Regression
        self.disp_regression = DisparityRegression(max_disp=self.disp_downsample)
        
        # 4. Context Upsampling
        self.context_upsample = ContextUpsample(up_scale=4)
        
        # Refinement network for upsampling guidance
        refine_channels = 64 if expanse_ratio == 4 else 128
        
        # Process backbone features
        self.refine_1 = nn.Sequential(
            ConvModule2d(
                in_channels=backbone_channels[0],
                out_channels=refine_channels,
                kernel_size=3,
                padding=1,
                bias=False,
                norm_layer=nn.BatchNorm2d(refine_channels, **bn_kwargs),
                act_layer=nn.ReLU(inplace=True),
            ),
            ConvModule2d(
                in_channels=refine_channels,
                out_channels=refine_channels // 2,
                kernel_size=3,
                padding=1,
                bias=False,
                norm_layer=nn.BatchNorm2d(refine_channels // 2, **bn_kwargs),
                act_layer=nn.ReLU(inplace=True),
            ),
        )
        
        # Process original image
        self.stem_2 = nn.Sequential(
            ConvModule2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
                norm_layer=nn.BatchNorm2d(32, **bn_kwargs),
                act_layer=nn.ReLU(inplace=True),
            ),
            ConvModule2d(
                in_channels=32,
                out_channels=16,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
                norm_layer=nn.BatchNorm2d(16, **bn_kwargs),
                act_layer=nn.ReLU(inplace=True),
            ),
        )
        
        # Feature fusion
        self.refine_2 = ConvModule2d(
            in_channels=refine_channels // 2 + 16,
            out_channels=16,
            kernel_size=3,
            padding=1,
            bias=False,
            norm_layer=nn.BatchNorm2d(16, **bn_kwargs),
            act_layer=nn.ReLU(inplace=True),
        )
        
        # Final upsampling to get 9-channel weights
        self.refine_3 = ConvTransposeModule2d(
            in_channels=16,
            out_channels=9,  # 3x3 neighborhood
            kernel_size=4,
            stride=2,
            padding=1,
            norm_layer=nn.BatchNorm2d(9, **bn_kwargs),
            act_layer=nn.ReLU(inplace=True),
        )
        
        # Upsample low-res disparity by 4x
        self.upsample_4x = hpp.nn.Interpolate(
            scale_factor=4,
            mode='bilinear',
            align_corners=False,
        )
        
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

    @fx_wrap()
    def _fuse_refine_features(
        self, 
        feat_high: Tensor, 
        feat_low: Tensor
    ) -> Tensor:
        """Fuse high-level and low-level features."""
        # Upsample high-level features
        feat_high_up = F.interpolate(
            feat_high,
            size=feat_low.shape[2:],
            mode='bilinear',
            align_corners=False,
        )
        # Concatenate
        fused = torch.cat([feat_high_up, feat_low], dim=1)
        return fused

    def forward(
        self, 
        left: Tensor, 
        right: Tensor,
        features_left: List[Tensor],
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            left: Left image [B, 3, H, W]
            right: Right image [B, 3, H, W]
            features_left: Multi-scale left features [p2, p3, p4, ...]
        
        Returns:
            disp_pred: Predicted disparity [B, 1, H, W]
        """
        left = self.quant(left)
        right = self.quant(right)
        
        # Step 1: Cost Volume Construction
        # Use p2 features (features_left[0]) for cost volume
        volume = self.cost_volume(features_left[0], features_left[0])
        
        # Step 2: Cost Aggregation
        encoding_volume = self.cost_agg(volume, features_left[:3])
        cost = encoding_volume[0]
        
        # Step 3: Disparity Regression
        init_disp = self.disp_regression(cost)
        
        # Step 4: Context Upsampling
        # Generate upsampling guidance
        xspx = self.refine_1(features_left[0])
        xspx_stem = self.stem_2(left)
        xspx_fused = self._fuse_refine_features(xspx, xspx_stem)
        xspx = self.refine_2(xspx_fused)
        spx_pred = self.refine_3(xspx)
        
        # Upsample initial disparity
        init_disp_up = self.upsample_4x(init_disp)
        
        # Context-aware upsampling
        disp_pred = self.context_upsample(init_disp_up, spx_pred)
        
        return self.dequant(disp_pred)

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        from hat.utils import qconfig_manager

        self.qconfig = qconfig_manager.get_default_qat_qconfig()
        
        # Set qconfig for sub-modules
        self.cost_volume.set_qconfig()
        self.cost_agg.set_qconfig()
        self.disp_regression.set_qconfig()
        self.context_upsample.set_qconfig()


@OBJECT_REGISTRY.register
class LightStereo_S(LightStereo):
    """LightStereo Small variant."""

    def __init__(self, bn_kwargs: Optional[dict] = None):
        super(LightStereo_S, self).__init__(
            max_disp=192,
            left_att=True,
            aggregation_blocks=[1, 2, 4],
            expanse_ratio=4,
            backbone_channels=[128, 128, 128],
            bn_kwargs=bn_kwargs,
        )


@OBJECT_REGISTRY.register
class LightStereo_M(LightStereo):
    """LightStereo Medium variant."""

    def __init__(self, bn_kwargs: Optional[dict] = None):
        super(LightStereo_M, self).__init__(
            max_disp=192,
            left_att=True,
            aggregation_blocks=[4, 8, 16],
            expanse_ratio=4,
            backbone_channels=[128, 128, 128],
            bn_kwargs=bn_kwargs,
        )


@OBJECT_REGISTRY.register
class LightStereo_L(LightStereo):
    """LightStereo Large variant."""

    def __init__(self, bn_kwargs: Optional[dict] = None):
        super(LightStereo_L, self).__init__(
            max_disp=192,
            left_att=True,
            aggregation_blocks=[8, 16, 32],
            expanse_ratio=8,
            backbone_channels=[128, 128, 128],
            bn_kwargs=bn_kwargs,
        )
