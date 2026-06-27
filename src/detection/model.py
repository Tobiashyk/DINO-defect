from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.retinanet import AnchorGenerator, RetinaNet

try:
    from torchvision.models import ResNet50_Weights
except ImportError:
    ResNet50_Weights = None


def load_model(weights: str = None, model_name: str = None, repo_dir: str = None):
    if weights is not None:
        print('Loading pretrained backbone weights from:', weights)
        return torch.hub.load(
            repo_dir,
            model_name,
            source='local',
            weights=weights,
        )

    print('No pretrained weights path given. Loading with random weights.')
    return torch.hub.load(
        repo_dir,
        model_name,
        source='local',
    )


class Dinov3FPNBackbone(nn.Module):
    def __init__(
        self,
        weights: str = None,
        model_name: str = None,
        repo_dir: str = None,
        fine_tune: bool = False,
        out_channels: int = 256,
        feature_layers: tuple[int, ...] = (2, 5, 8, 11),
    ):
        super().__init__()
        self.backbone_model = load_model(
            weights=weights,
            model_name=model_name,
            repo_dir=repo_dir,
        )
        self.feature_layers = feature_layers
        embed_dim = self.backbone_model.norm.normalized_shape[0]
        self.proj_layers = nn.ModuleList([
            nn.Conv2d(embed_dim, out_channels, kernel_size=1)
            for _ in self.feature_layers
        ])
        self.p6 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.p7 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.out_channels = out_channels

        for param in self.backbone_model.parameters():
            param.requires_grad = fine_tune

    def forward(self, x):
        features = self.backbone_model.get_intermediate_layers(
            x,
            n=self.feature_layers,
            reshape=True,
            return_class_token=False,
            norm=True,
        )
        projected = [proj(feature) for proj, feature in zip(self.proj_layers, features)]
        p3 = F.interpolate(projected[0], scale_factor=2.0, mode='nearest')
        p4 = projected[1]
        p5 = F.max_pool2d(projected[2], kernel_size=2, stride=2)
        p6 = self.p6(projected[3])
        p7 = self.p7(F.relu(p6))
        return OrderedDict(
            p3=p3,
            p4=p4,
            p5=p5,
            p6=p6,
            p7=p7,
        )


class ResNet50FPNBackbone(nn.Module):
    def __init__(self, fine_tune: bool = False):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if ResNet50_Weights is not None else None
        trainable_layers = 5 if fine_tune else 0
        self.backbone = resnet_fpn_backbone(
            backbone_name='resnet50',
            weights=weights,
            trainable_layers=trainable_layers,
        )
        self.out_channels = self.backbone.out_channels

    def forward(self, x):
        return self.backbone(x)


def dinov3_detection(
    fine_tune: bool = False,
    num_classes: int = 2,
    weights: str = None,
    model_name: str = None,
    repo_dir: str = None,
    resolution: list = [640, 640],
    nms: float = 0.45,
    backbone_name: str = 'dinov3',
):
    if backbone_name == 'resnet50_fpn':
        backbone = ResNet50FPNBackbone(fine_tune=fine_tune)
    else:
        backbone = Dinov3FPNBackbone(
            weights=weights,
            model_name=model_name,
            repo_dir=repo_dir,
            fine_tune=fine_tune,
        )

    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )

    return RetinaNet(
        backbone=backbone,
        num_classes=num_classes,
        anchor_generator=anchor_generator,
        min_size=resolution[0],
        max_size=resolution[1],
        nms_thresh=nms,
    )
