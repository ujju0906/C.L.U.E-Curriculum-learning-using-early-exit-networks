from .resnet_ee import EarlyExitResNet18
from .vit_ee import EarlyExitViT


def make_model(arch, ncls=10):
    """Every model returns a list of 4 exit logits, shallowest first."""
    if arch == "resnet18":
        return EarlyExitResNet18(ncls)
    if arch == "vit_small":
        return EarlyExitViT(ncls)
    if arch == "msdnet":
        from .msdnet_ee import make_msdnet
        return make_msdnet(ncls)
    if arch == "convnext_atto":
        from .convnext_ee import make_convnext_atto
        return make_convnext_atto(ncls)
    raise ValueError(f"unknown arch {arch}")
