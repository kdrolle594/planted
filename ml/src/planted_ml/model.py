import timm
import torch


def create_model(backbone: str, num_classes: int, pretrained: bool) -> torch.nn.Module:
    """A timm backbone with a fresh classifier head of `num_classes` outputs."""
    return timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)
