# Copyright (c) Horizon Robotics. All rights reserved.
"""
Cost Aggregation Module for LightStereo using Horizon Plugin Operators.

Implements MobileNetV2-style inverted residual blocks with channel boost.
"""

from typing import List, Optional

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
from hat.models.base_modules.basic_resnet_module import BasicResBlock
from hat.registry import OBJECT_REGISTRY
from hat.utils.model_helpers import fx_wrap

__all__ = [
    "MobileV2Residual",
    "AttentionModule",
    "Aggregation",
    "InvertedResidualBlock",
]


@OBJECT_REGISTRY.register
class InvertedResidualBlock(nn.Module):
    """
    Inverted Residual Block for Channel Boost.
    
    Structure: Expand -> Depthwise Conv -> Project with residual connection.
    
    Args:
        inp: Input channels.
        oup: Output channels.
        stride: Stride for depthwise convolution.
        expanse_ratio: Expansion ratio for channel boost.
        bn_kwargs: Dict for BN layer configuration.
    """

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int = 1,
        expanse_ratio: int = 4,
        bn_kwargs: Optional[dict] = None,
    ):
        super(InvertedResidualBlock, self).__init__()
        
        if bn_kwargs is None:
            bn_kwargs = {}
        
        self.stride = stride
        hidden_dim = int(inp * expanse_ratio)
        self.use_res_connect = (self.stride == 1 and inp == oup)
        
        # 1. Point-wise expansion (1x1 conv) - CHANNEL BOOST
        self.pwconv = ConvModule2d(
            in_channels=inp,
            out_channels=hidden_dim,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
            norm_layer=nn.BatchNorm2d(hidden_dim, **bn_kwargs),
            act_layer=nn.ReLU6(inplace=True),
        )
        
        # 2. Depthwise convolution (3x3) - spatial processing
        self.dwconv = ConvModule2d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=hidden_dim,  # Depthwise
            bias=False,
            norm_layer=nn.BatchNorm2d(hidden_dim, **bn_kwargs),
            act_layer=nn.ReLU6(inplace=True),
        )
        
        # 3. Point-wise projection (1x1 conv) - channel reduction
        self.pwliner = ConvModule2d(
            in_channels=hidden_dim,
            out_channels=oup,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
            norm_layer=nn.BatchNorm2d(oup, **bn_kwargs),
            act_layer=None,  # No activation after projection
        )
        
        # Residual connection using quantized FloatFunctional
        if self.use_res_connect:
            self.skip_add = hpp.nn.quantized.FloatFunctional()

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        identity = x
        
        feat = self.pwconv(x)   # Expand
        feat = self.dwconv(feat)  # Depthwise
        feat = self.pwliner(feat) # Project
        
        if self.use_res_connect:
            feat = self.skip_add.add(feat, identity)
        
        return feat

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        from hat.utils import qconfig_manager
        
        self.qconfig = qconfig_manager.get_default_qat_qconfig()
        
        if hasattr(self, 'skip_add'):
            self.skip_add.qconfig = qconfig_manager.get_default_qat_qconfig()


@OBJECT_REGISTRY.register
class MobileV2Residual(nn.Module):
    """
    MobileV2 Residual Block with shortcut connection.
    
    Compatible with horizon_plugin_pytorch quantization.
    
    Args:
        inp: Input channels.
        oup: Output channels.
        stride: Stride for depthwise convolution.
        expanse_ratio: Expansion ratio.
        bn_kwargs: Dict for BN layer configuration.
    """

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int = 1,
        expanse_ratio: int = 4,
        bn_kwargs: Optional[dict] = None,
    ):
        super(MobileV2Residual, self).__init__()
        
        if bn_kwargs is None:
            bn_kwargs = {}
        
        self.inverted_res = InvertedResidualBlock(
            inp=inp,
            oup=oup,
            stride=stride,
            expanse_ratio=expanse_ratio,
            bn_kwargs=bn_kwargs,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass."""
        return self.inverted_res(x)

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        self.inverted_res.set_qconfig()


@OBJECT_REGISTRY.register
class AttentionModule(nn.Module):
    """
    MSCA: Multi-Scale Convolutional Attention Module.
    
    Uses strip convolutions to capture elongated structures efficiently.
    
    Args:
        dim: Cost volume dimension (number of disparity channels).
        img_feat_dim: Image feature dimension for attention guidance.
        bn_kwargs: Dict for BN layer configuration.
    """

    def __init__(
        self,
        dim: int,
        img_feat_dim: int,
        bn_kwargs: Optional[dict] = None,
    ):
        super(AttentionModule, self).__init__()
        
        if bn_kwargs is None:
            bn_kwargs = {}
        
        # Project image feature to cost dimension
        self.conv0 = ConvModule2d(
            in_channels=img_feat_dim,
            out_channels=dim,
            kernel_size=1,
            bias=False,
            norm_layer=nn.BatchNorm2d(dim, **bn_kwargs),
            act_layer=None,
        )
        
        # Multi-scale strip convolutions (decomposed for efficiency)
        # 7x7 = 7x1 + 1x7
        self.conv0_1 = ConvModule2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=(1, 7),
            padding=(0, 3),
            groups=dim,
            bias=False,
            norm_layer=nn.BatchNorm2d(dim, **bn_kwargs),
            act_layer=None,
        )
        self.conv0_2 = ConvModule2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=(7, 1),
            padding=(3, 0),
            groups=dim,
            bias=False,
            norm_layer=nn.BatchNorm2d(dim, **bn_kwargs),
            act_layer=None,
        )
        
        # 11x11 = 11x1 + 1x11
        self.conv1_1 = ConvModule2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=(1, 11),
            padding=(0, 5),
            groups=dim,
            bias=False,
            norm_layer=nn.BatchNorm2d(dim, **bn_kwargs),
            act_layer=None,
        )
        self.conv1_2 = ConvModule2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=(11, 1),
            padding=(5, 0),
            groups=dim,
            bias=False,
            norm_layer=nn.BatchNorm2d(dim, **bn_kwargs),
            act_layer=None,
        )
        
        # 21x21 = 21x1 + 1x21
        self.conv2_1 = ConvModule2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=(1, 21),
            padding=(0, 10),
            groups=dim,
            bias=False,
            norm_layer=nn.BatchNorm2d(dim, **bn_kwargs),
            act_layer=None,
        )
        self.conv2_2 = ConvModule2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=(21, 1),
            padding=(10, 0),
            groups=dim,
            bias=False,
            norm_layer=nn.BatchNorm2d(dim, **bn_kwargs),
            act_layer=None,
        )
        
        # Final aggregation
        self.conv3 = ConvModule2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=1,
            bias=False,
            norm_layer=nn.BatchNorm2d(dim, **bn_kwargs),
            act_layer=None,
        )
        
        # Quantized operations for attention aggregation
        self.add_ops = nn.ModuleList([
            hpp.nn.quantized.FloatFunctional() for _ in range(4)
        ])
        self.mul_op = hpp.nn.quantized.FloatFunctional()
        
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

    @fx_wrap()
    def _aggregate_attention(self, attn: Tensor) -> Tensor:
        """Aggregate multi-scale attention features."""
        # Process with strip convolutions
        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)
        
        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)
        
        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)
        
        # Aggregate: attn + attn_0 + attn_1 + attn_2
        attn_sum = self.add_ops[0].add(attn, attn_0)
        attn_sum = self.add_ops[1].add(attn_sum, attn_1)
        attn_sum = self.add_ops[2].add(attn_sum, attn_2)
        
        attn_out = self.conv3(attn_sum)
        return attn_out

    def forward(self, cost: Tensor, img_feat: Tensor) -> Tensor:
        """
        Forward pass.
        
        Args:
            cost: Cost volume feature [B, D, H, W]
            img_feat: Left image feature from backbone [B, C, H, W]
        
        Returns:
            Attended cost: [B, D, H, W]
        """
        cost = self.quant(cost)
        img_feat = self.quant(img_feat)
        
        # Generate attention from image feature
        attn = self.conv0(img_feat)
        
        # Multi-scale aggregation
        attn = self._aggregate_attention(attn)
        
        # Apply attention to cost volume
        output = self.mul_op.mul(attn, cost)
        
        return self.dequant(output)

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        from hat.utils import qconfig_manager
        from horizon_plugin_pytorch.dtype import qint16

        self.qconfig = qconfig_manager.get_default_qat_qconfig()
        
        for op in self.add_ops:
            op.qconfig = qconfig_manager.get_qconfig(
                activation_qat_qkwargs={"dtype": qint16},
                activation_calibration_qkwargs={"dtype": qint16},
                activation_calibration_observer="mix",
            )
        
        self.mul_op.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )


@OBJECT_REGISTRY.register
class Aggregation(nn.Module):
    """
    2D Encoder-Decoder Cost Aggregation with Multi-Scale Attention.
    
    Uses MobileNetV2-style inverted residual blocks for channel boost.
    
    Args:
        in_channels: Input channels (max_disp // 4, typically 48).
        left_att: Whether to use MSCA attention.
        blocks: List of block counts for each stage [stage0, stage1, stage2].
        expanse_ratio: Expansion ratio for channel boost.
        backbone_channels: List of backbone feature channels [p2, p3, p4].
        bn_kwargs: Dict for BN layer configuration.
    """

    def __init__(
        self,
        in_channels: int = 48,
        left_att: bool = True,
        blocks: List[int] = [4, 8, 16],
        expanse_ratio: int = 4,
        backbone_channels: List[int] = [128, 128, 128],
        bn_kwargs: Optional[dict] = None,
    ):
        super(Aggregation, self).__init__()
        
        if bn_kwargs is None:
            bn_kwargs = {}
        
        self.left_att = left_att
        self.expanse_ratio = expanse_ratio
        
        # Encoder (downsampling path)
        # Stage 0: Resolution 1/4
        conv0 = [
            MobileV2Residual(
                in_channels, in_channels, stride=1,
                expanse_ratio=expanse_ratio, bn_kwargs=bn_kwargs
            ) for _ in range(blocks[0])
        ]
        self.conv0 = nn.Sequential(*conv0)
        
        # Stage 1: Downsample to 1/8
        self.conv1 = MobileV2Residual(
            in_channels, in_channels * 2,
            stride=2, expanse_ratio=expanse_ratio, bn_kwargs=bn_kwargs
        )
        conv2_add = [
            MobileV2Residual(
                in_channels * 2, in_channels * 2,
                stride=1, expanse_ratio=expanse_ratio, bn_kwargs=bn_kwargs
            ) for _ in range(blocks[1] - 1)
        ]
        self.conv2 = nn.Sequential(*conv2_add)
        
        # Stage 2: Downsample to 1/16
        self.conv3 = MobileV2Residual(
            in_channels * 2, in_channels * 4,
            stride=2, expanse_ratio=expanse_ratio, bn_kwargs=bn_kwargs
        )
        conv4_add = [
            MobileV2Residual(
                in_channels * 4, in_channels * 4,
                stride=1, expanse_ratio=expanse_ratio, bn_kwargs=bn_kwargs
            ) for _ in range(blocks[2] - 1)
        ]
        self.conv4 = nn.Sequential(*conv4_add)
        
        # Decoder (upsampling path)
        self.conv5 = ConvTransposeModule2d(
            in_channels=in_channels * 4,
            out_channels=in_channels * 2,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False,
            norm_layer=nn.BatchNorm2d(in_channels * 2, **bn_kwargs),
            act_layer=None,  # ReLU will be applied after skip connection
        )
        
        self.conv6 = ConvTransposeModule2d(
            in_channels=in_channels * 2,
            out_channels=in_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False,
            norm_layer=nn.BatchNorm2d(in_channels, **bn_kwargs),
            act_layer=None,
        )
        
        # Skip connection processing
        self.redir1 = MobileV2Residual(
            in_channels, in_channels, stride=1,
            expanse_ratio=expanse_ratio, bn_kwargs=bn_kwargs
        )
        self.redir2 = MobileV2Residual(
            in_channels * 2, in_channels * 2, stride=1,
            expanse_ratio=expanse_ratio, bn_kwargs=bn_kwargs
        )
        
        # Multi-Scale Convolutional Attention (MSCA)
        if self.left_att:
            self.att0 = AttentionModule(
                in_channels, backbone_channels[0], bn_kwargs
            )
            self.att2 = AttentionModule(
                in_channels * 2, backbone_channels[1], bn_kwargs
            )
            self.att4 = AttentionModule(
                in_channels * 4, backbone_channels[2], bn_kwargs
            )
        
        # ReLU activations for decoder
        self.relu = nn.ReLU(inplace=True)
        
        # Quantized add operations for skip connections
        self.skip_add5 = hpp.nn.quantized.FloatFunctional()
        self.skip_add6 = hpp.nn.quantized.FloatFunctional()
        
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

    @fx_wrap()
    def _decoder_stage5(self, x: Tensor, skip: Tensor) -> Tensor:
        """Decoder stage 5 with skip connection."""
        x = self.conv5(x)
        skip = self.redir2(skip)
        x = self.skip_add5.add(x, skip)
        x = self.relu(x)
        return x

    @fx_wrap()
    def _decoder_stage6(self, x: Tensor, skip: Tensor) -> Tensor:
        """Decoder stage 6 with skip connection."""
        x = self.conv6(x)
        skip = self.redir1(skip)
        x = self.skip_add6.add(x, skip)
        x = self.relu(x)
        return x

    def forward(self, x: Tensor, features_left: List[Tensor]) -> List[Tensor]:
        """
        Forward pass.
        
        Args:
            x: Cost volume [B, 48, H/4, W/4]
            features_left: Multi-scale left image features [p2, p3, p4]
        
        Returns:
            List of aggregated cost volumes.
        """
        x = self.quant(x)
        
        # Encoder with attention
        x = self.conv0(x)
        if self.left_att:
            x = self.att0(x, features_left[0])
        
        conv1 = self.conv1(x)  # Downsample to 1/8
        conv2 = self.conv2(conv1)
        if self.left_att:
            conv2 = self.att2(conv2, features_left[1])
        
        conv3 = self.conv3(conv2)  # Downsample to 1/16
        conv4 = self.conv4(conv3)
        if self.left_att:
            conv4 = self.att4(conv4, features_left[2])
        
        # Decoder with skip connections
        conv5 = self._decoder_stage5(conv4, conv2)
        conv6 = self._decoder_stage6(conv5, x)
        
        return [self.dequant(conv6)]

    def set_qconfig(self) -> None:
        """Set the quantization configuration."""
        from hat.utils import qconfig_manager
        from horizon_plugin_pytorch.dtype import qint16

        self.qconfig = qconfig_manager.get_default_qat_qconfig()
        
        # Set qint16 for skip connections
        self.skip_add5.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )
        self.skip_add6.qconfig = qconfig_manager.get_qconfig(
            activation_qat_qkwargs={"dtype": qint16},
            activation_calibration_qkwargs={"dtype": qint16},
            activation_calibration_observer="mix",
        )
        
        # Set qconfig for attention modules
        if self.left_att:
            self.att0.set_qconfig()
            self.att2.set_qconfig()
            self.att4.set_qconfig()
