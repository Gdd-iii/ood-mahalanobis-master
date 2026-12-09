import inspect
import torch.nn as nn
import torch.nn.functional as F

from .resnet import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
from .densenet import DenseNet3
from .ood_wrapper import OODClassifierWrapper, build_ood_model

__all__ = [
    "ResNet18",
    "ResNet34",
    "ResNet50",
    "ResNet101",
    "ResNet152",
    "DenseNet3",
    "OODClassifierWrapper",
    "build_ood_model",
    "get_resnet18",
    "get_densenet121",
    "get_vgg16",
    "get_vgg19",
    "get_model",
]


def _get_torchvision_models():
    try:
        import torchvision.models as tv_models
    except ImportError as exc:
        raise ImportError(
            "torchvision is required to build torchvision backbones (resnet18, densenet121, vgg16, vgg19). "
            "Install a matching torchvision package (e.g. `pip install torchvision`) or use 'resnet'/'resnet34'/'densenet'."
        ) from exc
    return tv_models


def _build_tv_model(factory):
    sig = inspect.signature(factory)
    if "weights" in sig.parameters:
        return factory(weights=None)
    return factory()


# load model
def get_resnet18(num_classes=2):
    tv_models = _get_torchvision_models()
    model = _build_tv_model(tv_models.resnet18)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features=in_features, out_features=num_classes)

    # function to extract multiple features
    def feature_list(x):
        out_list = []
        out = F.relu(model.bn1(model.conv1(x)))
        out_list.append(out)
        out = model.layer1(out)
        out_list.append(out)
        out = model.layer2(out)
        out_list.append(out)
        out = model.layer3(out)
        out_list.append(out)
        out = model.layer4(out)
        out_list.append(out)
        out = F.adaptive_avg_pool2d(out, output_size=(1, 1))
        out = out.view(out.size(0), -1)
        y = model.fc(out)
        return y, out_list

    # function to extract a specific feature
    def intermediate_forward(x, layer_index):
        out = F.relu(model.bn1(model.conv1(x)))
        if layer_index == 1:
            out = model.layer1(out)
        elif layer_index == 2:
            out = model.layer1(out)
            out = model.layer2(out)
        elif layer_index == 3:
            out = model.layer1(out)
            out = model.layer2(out)
            out = model.layer3(out)
        elif layer_index == 4:
            out = model.layer1(out)
            out = model.layer2(out)
            out = model.layer3(out)
            out = model.layer4(out)
        return out

    model.feature_list = feature_list
    model.intermediate_forward = intermediate_forward

    return model


def get_densenet121(num_classes=2):
    tv_models = _get_torchvision_models()
    model = _build_tv_model(tv_models.densenet121)
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, out_features=num_classes)
    return model


def get_vgg16(num_classes=2):
    tv_models = _get_torchvision_models()
    model = _build_tv_model(tv_models.vgg16)
    num_features = model.classifier[6].in_features
    features = list(model.classifier.children())[:-1]
    features.extend([nn.Linear(num_features, out_features=num_classes)])
    model.classifier = nn.Sequential(*features)
    return model


def get_vgg19(num_classes=2):
    tv_models = _get_torchvision_models()
    model = _build_tv_model(tv_models.vgg19)
    num_features = model.classifier[6].in_features
    features = list(model.classifier.children())[:-1]
    features.extend([nn.Linear(num_features, out_features=num_classes)])
    model.classifier = nn.Sequential(*features)
    return model


def get_model(model, num_classes=None):
    name = model.lower()
    if name in ("resnet", "resnet34"):
        return ResNet34(num_c=10 if num_classes is None else num_classes)
    if name in ("densenet", "densenet3"):
        return DenseNet3(100, 10 if num_classes is None else num_classes)
    if name == "resnet18":
        return get_resnet18(2 if num_classes is None else num_classes)
    if name == "densenet121":
        return get_densenet121(2 if num_classes is None else num_classes)
    if name == "vgg16":
        return get_vgg16(2 if num_classes is None else num_classes)
    if name == "vgg19":
        return get_vgg19(2 if num_classes is None else num_classes)
    raise ValueError(
        f"Unknown model '{model}'. Supported models: "
        "resnet, resnet34, densenet, densenet3, resnet18, densenet121, vgg16, vgg19."
    )
