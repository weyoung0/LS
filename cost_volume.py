# Copyright (c) Horizon Robotics. All rights reserved.
"""
Cost Volume Construction for LightStereo using Horizon Plugin Operators.

This module implements correlation-based cost volume using horizon_plugin_pytorch
quantization-friendly operators.
"""

from typing import List

import horizon_plugin_pytorch as hpp
import torch
import torch.nn as nn
from horizon_plugin_pytorch.quantization import QuantStub
from torch import Tensor
from torch.quantization import DeQuantStub

from hat.models.base_modules.conv_module import (
    ConvModule2d,
    ConvTransposeModule2d,
)
from hat.registry import OBJECT_REGISTRY
from hat.utils.model_helpers import fx_wrap

__all__ = ["CorrelationVolume"]


@OBJECT_REGISTRY.register
class CorrelationVolume(nn.Module):
    """
    Correlation-based 3D Cost Volume Construction for LightStereo.
    
    Uses quantization-friendly operators from horizon_plugin_pytorch.
    
    Args:
        max_disp: Maximum disparity value (at 1/4 resolution).
                  For full resolution 192, this should be 48.
    """

    def __init__(
        self,
        max_disp: int = 48,
    ):
        super(CorrelationVolume, self).__init__()
        self.max_disp = max_disp
        
        # Padding modules for shifting right feature
        self.gc_pad = nn.ModuleList()
        # Multiplication operators for correlation (quantized)
        self.gc_mul = nn.ModuleList()
        # Mean operators for channel averaging (quantized)
        self.gc_mean = nn.ModuleList()
        # Concatenation operators (quantized)
        self.gc_cat = hpp.nn.quantized.FloatFunctional()
        
        for i in range(max_disp):
            # ZeroPad2d(padding=(left, right, top, bottom))
            # For disparity i, we need to pad i zeros on the left
            self.gc_pad.append(nn.ZeroPad2d(padding=(i, 0, 0, 0)))
            self.gc_mul.append(hpp.nn.quantized.FloatFunctional())
            self.gc_mean.append(hpp.nn.quantized.FloatFunctional())
        
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

    @fx_wrap()
    def build_volume(
        self, 
        left_feature: Tensor, 
        right_feature: Tensor
    ) -> Tensor:
        """
        Build 3D cost volume using correlation.
        
        Args:
            left_feature: [B, C, H, W] - left image features
            right_feature: [B, C, H, W] - right image features
        
        Returns:
            volume: [B, max_disp, H, W] - 3D cost volume
        """
        B, C, H, W = left_feature.shape
        
        tmp_volume = []
        for i in range(self.max_disp):
            if i > 0:
                # Multiply left[:, :, :, i:] with right[:, :, :, :-i]
                # and compute mean across channel dimension
                cost = self.gc_mul[i].mul(
                    left_feature[:, :, :, i:],
                    right_feature[:, :, :, :-i]
                )
                # Mean across channels (dim=1)
                tmp = self.gc_mean[i].mean(cost, dim=1, keepdim=True)
                # Pad to restore width
                tmp_volume.append(self.gc_pad[i](tmp))
            else:
                # For disparity 0, no shift needed
                cost = self.gc_mul[i].mul(left_feature, right_feature)
                tmp = self.gc_mean[i].mean(cost, dim=1, keepdim=True)
                tmp_volume.append(tmp)
        
        # Concatenate along disparity dimension
        volume = self.gc_cat.cat(tmp_volume, dim=1)
        # Reshape to [B, max_disp, H, W]
        volume = volume.view(B, self.max_disp, H, W)
        
        return volume

    def forward(
        self, 
        left_feature: Tensor, 
        right_feature: Tensor
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            left_feature: [B, C, H, W] - left image features
            right_feature: [B, C, H, W] - right image features
        
        Returns:
            volume: [B, max_disp, H, W] - 3D cost volume
        """
        left_feature = self.quant(left_feature)
        right_feature = self.quant(right_feature)
        
        volume = self.build_volume(left_feature, right_feature)
        
        return self.dequant(volume)

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        from hat.utils import qconfig_manager
        from horizon_plugin_pytorch.dtype import qint16

        self.qconfig = qconfig_manager.get_default_qat_qconfig()
        
        # Set qint16 for cost volume operations to maintain precision
        for m in self.gc_mul:
            m.qconfig = qconfig_manager.get_qconfig(
                activation_qat_qkwargs={"dtype": qint16},
                activation_calibration_qkwargs={"dtype": qint16},
                activation_calibration_observer="mix",
            )
        
        for m in self.gc_mean:
            m.qconfig = qconfig_manager.get_qconfig(
                activation_qat_qkwargs={"dtype": qint16},
                activation_calibration_qkwargs={"dtype": qint16},
                activation_calibration_observer="mix",
            )
        
        for m in self.gc_pad:
            m.qconfig = qconfig_manager.get_qconfig(
                activation_qat_qkwargs={"dtype": qint16},
                activation_calibration_qkwargs={"dtype": qint16},
                activation_calibration_observer="mix",
            )
        
        self.gc_cat.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )


@OBJECT_REGISTRY.register
class GroupCorrelationVolume(nn.Module):
    """
    Group-wise Correlation Volume (GWC) for stereo matching.
    
    Divides features into groups and computes correlation within each group.
    
    Args:
        max_disp: Maximum disparity value.
        num_groups: Number of groups for group-wise correlation.
    """

    def __init__(
        self,
        max_disp: int = 48,
        num_groups: int = 4,
    ):
        super(GroupCorrelationVolume, self).__init__()
        self.max_disp = max_disp
        self.num_groups = num_groups
        
        # Padding modules
        self.gc_pad = nn.ModuleList()
        # Group-wise multiplication
        self.gc_mul = nn.ModuleList()
        # Group-wise mean
        self.gc_mean = nn.ModuleList()
        # Concatenation
        self.gc_cat = hpp.nn.quantized.FloatFunctional()
        
        for i in range(max_disp):
            self.gc_pad.append(nn.ZeroPad2d(padding=(i, 0, 0, 0)))
            self.gc_mul.append(hpp.nn.quantized.FloatFunctional())
            self.gc_mean.append(hpp.nn.quantized.FloatFunctional())
        
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

    @fx_wrap()
    def build_gwc_volume(
        self, 
        left_feature: Tensor, 
        right_feature: Tensor
    ) -> Tensor:
        """
        Build group-wise correlation volume.
        
        Args:
            left_feature: [B, C, H, W] - left image features
            right_feature: [B, C, H, W] - right image features
        
        Returns:
            volume: [B, num_groups * max_disp, H, W]
        """
        B, C, H, W = left_feature.shape
        assert C % self.num_groups == 0, "Channels must be divisible by num_groups"
        
        # Reshape to groups
        group_channels = C // self.num_groups
        left_groups = left_feature.view(B, self.num_groups, group_channels, H, W)
        right_groups = right_feature.view(B, self.num_groups, group_channels, H, W)
        
        tmp_volume = []
        for i in range(self.max_disp):
            if i > 0:
                # Group-wise correlation
                left_shift = left_groups[:, :, :, :, i:]
                right_shift = right_groups[:, :, :, :, :-i]
                cost = self.gc_mul[i].mul(left_shift, right_shift)
                # Mean across group channels
                tmp = self.gc_mean[i].mean(cost, dim=2)  # [B, num_groups, H, W-1]
                # Pad to restore width
                tmp_volume.append(self.gc_pad[i](tmp))
            else:
                cost = self.gc_mul[i].mul(left_groups, right_groups)
                tmp = self.gc_mean[i].mean(cost, dim=2)
                tmp_volume.append(tmp)
        
        # Concatenate along disparity dimension
        volume = self.gc_cat.cat(tmp_volume, dim=1)
        volume = volume.view(B, self.num_groups * self.max_disp, H, W)
        
        return volume

    def forward(
        self, 
        left_feature: Tensor, 
        right_feature: Tensor
    ) -> Tensor:
        """Forward pass."""
        left_feature = self.quant(left_feature)
        right_feature = self.quant(right_feature)
        
        volume = self.build_gwc_volume(left_feature, right_feature)
        
        return self.dequant(volume)

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        from hat.utils import qconfig_manager
        from horizon_plugin_pytorch.dtype import qint16

        self.qconfig = qconfig_manager.get_default_qat_qconfig()
        
        for m in self.gc_mul:
            m.qconfig = qconfig_manager.get_qconfig(
                activation_qat_qkwargs={"dtype": qint16},
                activation_calibration_qkwargs={"dtype": qint16},
                activation_calibration_observer="mix",
            )
        
        for m in self.gc_mean:
            m.qconfig = qconfig_manager.get_qconfig(
                activation_qat_qkwargs={"dtype": qint16},
                activation_calibration_qkwargs={"dtype": qint16},
                activation_calibration_observer="mix",
            )
