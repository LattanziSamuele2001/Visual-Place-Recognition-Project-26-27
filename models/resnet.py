"""ResNet backbone truncated at conv4 (layer3) or conv5 (layer4) + aggregation."""

import torch
import torch.nn.functional as F
from torchvision import models

from models.gem import GeM
from models.netvlad import NetVLAD
from models.salad import SALAD

AGGREGATIONS = ("avg", "gem", "netvlad", "salad")
BACKBONE_TRAINING = ("frozen", "last_stage", "full")
CROP_LAYERS = ("layer3", "layer4")
STAGE_CHANNELS = {
    "resnet18": {"layer3": 256, "layer4": 512},
    "resnet50": {"layer3": 1024, "layer4": 2048},
}


class ResNetDescriptor(torch.nn.Module):
    """ResNet feature extractor + aggregation layer, returning L2-normalised descriptors.

    backbone_training:
      - "frozen":     no backbone parameter is trained (only the aggregator, if any)
      - "last_stage": only the last kept residual stage (layer3 or layer4) is trained
      - "full":       the whole truncated backbone is trained end to end
    BatchNorm layers always use their ImageNet running statistics (see train()).
    """

    def __init__(
        self,
        aggregation="gem",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet18",
        crop_layer="layer3",
        netvlad_clusters=64,
        salad_clusters=64,
        salad_cluster_dim=128,
        salad_token_dim=256,
    ):
        super().__init__()
        if backbone_training not in BACKBONE_TRAINING:
            raise ValueError(f"Unsupported backbone training mode: {backbone_training}")
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"Unsupported aggregation: {aggregation}")
        if crop_layer not in CROP_LAYERS:
            raise ValueError(f"Unsupported crop layer: {crop_layer}")

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet50(weights=weights)
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = models.resnet18(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        stages = [
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3,
        ]
        if crop_layer == "layer4":
            stages.append(resnet.layer4)
        self.backbone = torch.nn.Sequential(*stages)  # avgpool and fc are discarded
        channels = STAGE_CHANNELS[backbone_name][crop_layer]

        for parameter in self.backbone.parameters():
            parameter.requires_grad_(backbone_training == "full")
        if backbone_training == "last_stage":
            for parameter in stages[-1].parameters():
                parameter.requires_grad_(True)

        if aggregation == "avg":
            self.aggregator = None
            self.output_dim = channels
        elif aggregation == "gem":
            self.aggregator = GeM()
            self.output_dim = channels
        elif aggregation == "netvlad":
            self.aggregator = NetVLAD(clusters_num=netvlad_clusters, dim=channels)
            self.output_dim = netvlad_clusters * channels
        else:
            self.aggregator = SALAD(
                num_channels=channels,
                num_clusters=salad_clusters,
                cluster_dim=salad_cluster_dim,
                token_dim=salad_token_dim,
            )
            self.output_dim = salad_clusters * salad_cluster_dim + salad_token_dim

        self.backbone_training = backbone_training
        self.backbone_name = backbone_name
        self.aggregation = aggregation
        self.crop_layer = crop_layer
        self.feature_channels = channels
        self.model_config = {
            "aggregation": aggregation,
            "backbone_name": backbone_name,
            "backbone_training": backbone_training,
            "crop_layer": crop_layer,
            "netvlad_clusters": netvlad_clusters,
            "salad_clusters": salad_clusters,
            "salad_cluster_dim": salad_cluster_dim,
            "salad_token_dim": salad_token_dim,
        }

    @classmethod
    def from_config(cls, config, pretrained=False):
        return cls(pretrained=pretrained, **config)

    def forward(self, images):
        features = self.extract_features(images)
        descriptors = self.pool_features(features)
        return F.normalize(descriptors.flatten(1).float(), p=2, dim=1)

    def extract_features(self, images):
        """Spatial feature map of the truncated ResNet: [B, C, H/16, W/16] for layer3."""
        return self.backbone(images)

    def pool_features(self, features):
        """Aggregate a spatial feature map into one vector per image."""
        if self.aggregation == "avg":
            return F.adaptive_avg_pool2d(features, 1)
        if self.aggregation == "gem":
            return self.gem_pool(features)
        return self.aggregator(features)

    def gem_pool(self, features):
        """GeM pooling, shape [batch, channels, 1, 1]."""
        return self.aggregator(features)

    def head_parameters(self):
        return [] if self.aggregator is None else list(self.aggregator.parameters())

    def train(self, mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self
