"""
EfficientPose - 双流中期融合版
RGB 分支 + LiDAR(BEV) 分支 -> 多尺度融合 -> BiFPN -> 预测头
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .efficientnet import EfficientNetBackbone
from .bifpn import BiFPN


class RegressionHead(nn.Module):
    def __init__(self, in_channels, num_anchors=9):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * 4, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.conv(x)


class ClassificationHead(nn.Module):
    def __init__(self, in_channels, num_classes, num_anchors=9):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * num_classes, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.conv(x)


class RotationHead(nn.Module):
    def __init__(self, in_channels, num_anchors=9):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * 6, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.conv(x)


class TranslationHead(nn.Module):
    def __init__(self, in_channels, num_anchors=9):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_anchors * 3, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.conv(x)


class FeatureFusionBlock(nn.Module):
    """
    中期融合模块：
    RGB feat + LiDAR feat -> attention/gated fusion
    """
    def __init__(self, rgb_channels, lidar_channels, out_channels):
        super().__init__()
        self.rgb_proj = nn.Conv2d(rgb_channels, out_channels, kernel_size=1)
        self.lidar_proj = nn.Conv2d(lidar_channels, out_channels, kernel_size=1)

        self.rgb_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.lidar_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, rgb_feat, lidar_feat):
        rgb_feat = self.rgb_proj(rgb_feat)
        lidar_feat = self.lidar_proj(lidar_feat)

        rgb_w = self.rgb_gate(rgb_feat)
        lidar_w = self.lidar_gate(lidar_feat)

        rgb_feat = rgb_feat * rgb_w
        lidar_feat = lidar_feat * lidar_w

        fused = torch.cat([rgb_feat, lidar_feat], dim=1)
        fused = self.fuse(fused)
        return fused


class LidarBackbone(nn.Module):
    """
    轻量 LiDAR-BEV backbone
    输出三个尺度特征，对齐 RGB backbone 的 P3/P4/P5
    """
    def __init__(self, base_channels=32):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=3, stride=2, padding=1),   # 1/2
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, stride=2, padding=1),  # 1/4
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),  # 1/8
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True)
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),  # 1/16
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True)
        )

        self.stage4 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=3, stride=2, padding=1),  # 1/32
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.stage1(x)
        p3 = self.stage2(x)   # 1/8
        p4 = self.stage3(p3)  # 1/16
        p5 = self.stage4(p4)  # 1/32
        return [p3, p4, p5]


class EfficientPose(nn.Module):
    """EfficientPose 双流中期融合模型"""

    def __init__(self, phi=0, num_classes=1, pretrained=True, in_channels=3):
        super().__init__()
        self.phi = phi
        self.num_classes = num_classes

        self.rgb_backbone = EfficientNetBackbone(
            phi=phi,
            pretrained=pretrained,
            in_channels=3
        )

        rgb_channels_list = self.rgb_backbone.feature_info

        self.lidar_backbone = LidarBackbone(base_channels=32)
        lidar_channels_list = [64, 128, 256]

        self.fusion_out_channels = [c for c in rgb_channels_list]

        self.fusion_p3 = FeatureFusionBlock(
            rgb_channels=rgb_channels_list[0],
            lidar_channels=lidar_channels_list[0],
            out_channels=self.fusion_out_channels[0]
        )
        self.fusion_p4 = FeatureFusionBlock(
            rgb_channels=rgb_channels_list[1],
            lidar_channels=lidar_channels_list[1],
            out_channels=self.fusion_out_channels[1]
        )
        self.fusion_p5 = FeatureFusionBlock(
            rgb_channels=rgb_channels_list[2],
            lidar_channels=lidar_channels_list[2],
            out_channels=self.fusion_out_channels[2]
        )

        self.bifpn_channels = 64 + phi * 16
        self.bifpn = BiFPN(
            in_channels_list=self.fusion_out_channels,
            num_channels=self.bifpn_channels,
            num_layers=3 + phi
        )

        self.num_anchors = 9
        self.regression_head = RegressionHead(self.bifpn_channels, self.num_anchors)
        self.classification_head = ClassificationHead(self.bifpn_channels, num_classes, self.num_anchors)
        self.rotation_head = RotationHead(self.bifpn_channels, self.num_anchors)
        self.translation_head = TranslationHead(self.bifpn_channels, self.num_anchors)

    def forward(self, image, lidar=None):
        """
        Args:
            image: [B, 3, H, W]
            lidar: [B, 1, H, W]
        """
        if lidar is None:
            raise ValueError("双流模型必须输入 lidar 分支数据")

        rgb_feats = self.rgb_backbone(image)      # [P3, P4, P5]
        lidar_feats = self.lidar_backbone(lidar)  # [P3, P4, P5]

        fused_feats = [
            self.fusion_p3(rgb_feats[0], lidar_feats[0]),
            self.fusion_p4(rgb_feats[1], lidar_feats[1]),
            self.fusion_p5(rgb_feats[2], lidar_feats[2]),
        ]

        features = self.bifpn(fused_feats)
        feat = features[0]

        bbox_pred = self.regression_head(feat)
        class_pred = self.classification_head(feat)
        rotation_pred = self.rotation_head(feat)
        translation_pred = self.translation_head(feat)

        B = image.shape[0]
        H, W = feat.shape[-2:]
        N = self.num_anchors * H * W

        bbox_pred = bbox_pred.permute(0, 2, 3, 1).reshape(B, N, 4)
        class_pred = class_pred.permute(0, 2, 3, 1).reshape(B, N, self.num_classes)
        rotation_pred = rotation_pred.permute(0, 2, 3, 1).reshape(B, N, 6)
        translation_pred = translation_pred.permute(0, 2, 3, 1).reshape(B, N, 3)

        return {
            'bbox': bbox_pred,
            'class': class_pred,
            'rotation': rotation_pred,
            'translation': translation_pred
        }

    def freeze_backbone(self):
        for param in self.rgb_backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.rgb_backbone.parameters():
            param.requires_grad = True


if __name__ == "__main__":
    model = EfficientPose(phi=0, num_classes=1, pretrained=False)
    image = torch.randn(2, 3, 512, 512)
    lidar = torch.randn(2, 1, 512, 512)
    outputs = model(image, lidar)

    print("EfficientPose 双流中期融合测试:")
    for key, val in outputs.items():
        print(f"  {key}: {val.shape}")