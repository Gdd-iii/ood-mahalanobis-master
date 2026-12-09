"""
Adapted 2020 by Irena Gao
Forked from Kimin Lee: https://github.com/pokaxpoka/deep_Mahalanobis_detector
Original code from: https://github.com/aaron-xichen/pytorch-playground

Functions to load datasets used in experiments.
"""

import os
import torch
from torch.utils.data import DataLoader

from utils_modern import (
    check_dataset_path,
    get_default_num_workers,
    get_device,
    safe_torch_load,
)

try:
    from torchvision import datasets, transforms
except ImportError as exc:
    datasets = None
    transforms = None
    _TORCHVISION_IMPORT_ERROR = exc
else:
    _TORCHVISION_IMPORT_ERROR = None


def _require_torchvision():
    if datasets is None or transforms is None:
        raise ImportError(
            "torchvision is required to load image datasets (CIFAR-10/100, SVHN, ImageFolder). "
            "Install a matching torchvision package (e.g. `pip install torchvision`)."
        ) from _TORCHVISION_IMPORT_ERROR


if transforms is not None:
    # resnet transform
    TRANSFORM = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    MALARIA_TRANSFORMS = {
        'train': transforms.Compose([
            transforms.Resize(128),
            transforms.CenterCrop(124),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        'test': transforms.Compose([
            transforms.Resize(128),
            transforms.CenterCrop(124),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    }
else:
    TRANSFORM = None
    MALARIA_TRANSFORMS = None


def getSVHN(
    batch_size,
    TF=None,
    data_root='/tmp/public_dataset/pytorch',
    train=True,
    val=True,
    download=True,
    **kwargs,
):
    _require_torchvision()
    TF = TRANSFORM if TF is None else TF
    target_dir = check_dataset_path('svhn', data_root=data_root, auto_download=download)
    num_workers = get_default_num_workers(kwargs.pop('num_workers', None))
    kwargs.pop('input_size', None)

    ds = []
    if train:
        train_loader = DataLoader(
            datasets.SVHN(
                root=target_dir,
                split='train',
                download=download,
                transform=TF,
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(train_loader)

    if val:
        test_loader = DataLoader(
            datasets.SVHN(
                root=target_dir,
                split='test',
                download=download,
                transform=TF,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(test_loader)

    return ds[0] if len(ds) == 1 else ds


def getCIFAR10(
    batch_size,
    TF=None,
    data_root='/tmp/public_dataset/pytorch',
    train=True,
    val=True,
    download=True,
    **kwargs,
):
    _require_torchvision()
    TF = TRANSFORM if TF is None else TF
    target_dir = check_dataset_path('cifar10', data_root=data_root, auto_download=download)
    num_workers = get_default_num_workers(kwargs.pop('num_workers', None))
    kwargs.pop('input_size', None)

    ds = []
    if train:
        train_loader = DataLoader(
            datasets.CIFAR10(
                root=target_dir,
                train=True,
                download=download,
                transform=TF,
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(train_loader)

    if val:
        test_loader = DataLoader(
            datasets.CIFAR10(
                root=target_dir,
                train=False,
                download=download,
                transform=TF,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(test_loader)

    return ds[0] if len(ds) == 1 else ds


def getCIFAR100(
    batch_size,
    TF=None,
    data_root='/tmp/public_dataset/pytorch',
    train=True,
    val=True,
    download=True,
    **kwargs,
):
    _require_torchvision()
    TF = TRANSFORM if TF is None else TF
    target_dir = check_dataset_path('cifar100', data_root=data_root, auto_download=download)
    num_workers = get_default_num_workers(kwargs.pop('num_workers', None))
    kwargs.pop('input_size', None)

    ds = []
    if train:
        train_loader = DataLoader(
            datasets.CIFAR100(
                root=target_dir,
                train=True,
                download=download,
                transform=TF,
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(train_loader)

    if val:
        test_loader = DataLoader(
            datasets.CIFAR100(
                root=target_dir,
                train=False,
                download=download,
                transform=TF,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(test_loader)

    return ds[0] if len(ds) == 1 else ds


def getMALARIA(
    batch_size,
    dataset_name='malaria',
    TF=None,
    data_root='/tmp/public_dataset/pytorch',
    train=True,
    val=True,
    test=False,
    **kwargs,
):
    _require_torchvision()
    requested_splits = []
    if train:
        requested_splits.append('train')
    if val:
        requested_splits.append('val')
    if test:
        requested_splits.append('test')

    target_dir = check_dataset_path(
        dataset_name,
        data_root=data_root,
        auto_download=False,
        splits=tuple(requested_splits),
    )
    num_workers = get_default_num_workers(kwargs.pop('num_workers', None))
    kwargs.pop('input_size', None)

    train_tf = MALARIA_TRANSFORMS['train'] if TF is None else TF
    test_tf = MALARIA_TRANSFORMS['test'] if TF is None else TF

    ds = []
    if train:
        train_loader = DataLoader(
            datasets.ImageFolder(
                root=os.path.join(target_dir, 'train'),
                transform=train_tf,
            ),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(train_loader)
        print("Loaded {} / train".format(len(train_loader.dataset)))
        print(train_loader.dataset.classes)

    if val:
        val_loader = DataLoader(
            datasets.ImageFolder(
                root=os.path.join(target_dir, 'val'),
                transform=test_tf,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(val_loader)
        print("Loaded {} / val".format(len(val_loader.dataset)))
        print(val_loader.dataset.classes)

    if test:
        test_loader = DataLoader(
            datasets.ImageFolder(
                root=os.path.join(target_dir, 'test'),
                transform=test_tf,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            **kwargs,
        )
        ds.append(test_loader)
        print("Loaded {} / test".format(len(test_loader.dataset)))
        print(test_loader.dataset.classes)

    return ds[0] if len(ds) == 1 else ds


def getTargetDataSet(data_type, batch_size, data_path='./data', download=True, num_workers=None):
    """Load in-distribution train and test DataLoaders."""
    workers = get_default_num_workers(num_workers)
    if data_type == 'cifar10':
        train_loader, test_loader = getCIFAR10(
            batch_size=batch_size, TF=TRANSFORM, data_root=data_path, download=download, num_workers=workers
        )
    elif data_type == 'cifar100':
        train_loader, test_loader = getCIFAR100(
            batch_size=batch_size, TF=TRANSFORM, data_root=data_path, download=download, num_workers=workers
        )
    elif data_type == 'svhn':
        train_loader, test_loader = getSVHN(
            batch_size=batch_size, TF=TRANSFORM, data_root=data_path, download=download, num_workers=workers
        )
    elif data_type in ('malaria', 'malaria2'):
        train_loader, test_loader = getMALARIA(
            batch_size=batch_size, dataset_name=data_type, data_root=data_path, num_workers=workers
        )
    else:
        raise ValueError(
            f"Unsupported target dataset '{data_type}'. Expected one of: "
            "cifar10, cifar100, svhn, malaria, malaria2."
        )

    return train_loader, test_loader


def getNonTargetDataSet(data_type, batch_size, data_path='./data', download=True, num_workers=None):
    """Load out-of-distribution test DataLoader."""
    _require_torchvision()
    workers = get_default_num_workers(num_workers)
    if data_type == 'cifar10':
        _, test_loader = getCIFAR10(
            batch_size=batch_size, TF=TRANSFORM, data_root=data_path, download=download, num_workers=workers
        )
    elif data_type == 'svhn':
        _, test_loader = getSVHN(
            batch_size=batch_size, TF=TRANSFORM, data_root=data_path, download=download, num_workers=workers
        )
    elif data_type == 'cifar100':
        _, test_loader = getCIFAR100(
            batch_size=batch_size, TF=TRANSFORM, data_root=data_path, download=download, num_workers=workers
        )
    elif data_type in ('imagenet_resize', 'lsun_resize'):
        target_dir = check_dataset_path(data_type, data_root=data_path, auto_download=False)
        testsetout = datasets.ImageFolder(target_dir, transform=TRANSFORM)
        test_loader = DataLoader(
            testsetout,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
        )
    elif data_type in ('malaria', 'malaria2'):
        _, test_loader = getMALARIA(
            batch_size=batch_size, dataset_name=data_type, data_root=data_path, num_workers=workers
        )
    else:
        raise ValueError(
            f"Unsupported non-target dataset '{data_type}'. Expected one of: "
            "cifar10, cifar100, svhn, imagenet_resize, lsun_resize, malaria, malaria2."
        )
    return test_loader


def getAdversarialDataSet(
    attack_type,
    model,
    data_type,
    batch_size,
    adv_path='./output/adversarial/',
    device=None,
):
    """Load attacked tensors saved by Generate_Adversarial.py onto `device`."""
    target_device = device if device is not None else get_device()
    subdir = os.path.join(adv_path, f'{model}_{data_type}')
    adv_file = os.path.join(subdir, f'adv_data_{model}_{data_type}_{attack_type}.pth')
    label_file = os.path.join(subdir, f'label_{model}_{data_type}_{attack_type}.pth')

    adv = safe_torch_load(adv_file, map_location=target_device, weights_only=True)
    label = safe_torch_load(label_file, map_location=target_device, weights_only=True)
    return zip(adv.split(batch_size), label.split(batch_size))


if __name__ == '__main__':
    getMALARIA(100, dataset_name='malaria', data_root='./data')
