"""Model zoo: a CNN trained from scratch and ImageNet-pretrained backbones from timm."""
import timm
import torch.nn as nn

TIMM_NAMES = {
    "resnet50": "resnet50.a1_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "vit_small": "vit_small_patch16_224.augreg_in21k_ft_in1k",
}


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Baseline: 5 VGG-style blocks (32->512 channels) + global average pooling."""

    def __init__(self, num_classes=6, dropout=0.3):
        super().__init__()
        chans = [3, 32, 64, 128, 256, 512]
        self.features = nn.Sequential(*[conv_block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(512, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, num_classes=6, pretrained=True):
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    return timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=num_classes,
                             drop_rate=0.2)


def param_groups(model, name, lr, backbone_lr_mult=0.1, weight_decay=0.05):
    """Lower learning rate for the pretrained backbone than for the new classifier head."""
    if name == "simple_cnn":
        return [{"params": model.parameters(), "lr": lr, "weight_decay": weight_decay}]
    head = set(id(p) for p in model.get_classifier().parameters())
    backbone = [p for p in model.parameters() if id(p) not in head]
    return [{"params": backbone, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
            {"params": list(model.get_classifier().parameters()), "lr": lr, "weight_decay": weight_decay}]


def gradcam_target_layer(model, name):
    return {
        "simple_cnn": lambda m: m.features[-1],
        "resnet50": lambda m: m.layer4[-1],
        "efficientnet_b0": lambda m: m.conv_head,
        "convnext_tiny": lambda m: m.stages[-1],
        "vit_small": lambda m: m.blocks[-1].norm1,
    }[name](model)
