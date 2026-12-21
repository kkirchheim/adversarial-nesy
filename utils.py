import torch 
from pytorch_ood.utils import fix_random_seed


@torch.no_grad()
def extract_features(model, x):
    """Pre-logit features for one batch, already on the model's device.

    Uses ``model.features(x)`` when the class defines it (``wrn40.WRN40_2`` does), else
    the manual torchvision-ResNet stem-through-avgpool-flatten.
    """
    if hasattr(model, "features"):
        return model.features(x)
    out = model.conv1(x)
    out = model.bn1(out)
    out = model.relu(out)
    out = model.maxpool(out)
    out = model.layer1(out)
    out = model.layer2(out)
    out = model.layer3(out)
    out = model.layer4(out)
    out = model.avgpool(out)
    return torch.flatten(out, 1)


fix_random_seed(123)

def seed_worker(worker_id):
    fix_random_seed(worker_id)