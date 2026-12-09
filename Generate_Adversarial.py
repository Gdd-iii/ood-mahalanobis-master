"""
Adapted 2020 by Irena Gao
Forked from Kimin Lee: https://github.com/pokaxpoka/deep_Mahalanobis_detector

Functions to perturb datasets used in experiments.
"""

import argparse
import os

import torch
import torch.nn as nn
import tqdm

import data_loader
import lib.adversary as adversary
import models
from utils_modern import (
    check_pretrained_path,
    get_device,
    get_model_device,
    get_num_classes,
    safe_torch_load,
    set_seed,
)


NET_PATH = './pre_trained'
SAVE_PATH = './output/adversarial'

ADVERSARIAL = ["fgsm", "deepfool", "bim", "cwl2"]

ADV_NOISE = {
    'fgsm': 0.05,
    'bim': 0.01,
    'deepfool': {
        'cifar10': 0.18,
        'cifar100': 0.03,
        'svhn': 0.1,
        'malaria': 0.18,
    },
    'cwl2': None,
}

RANDOM_NOISE_SIZE = {
    'fgsm': {
        'cifar10': 0.25 / 4,
        'cifar100': 0.25 / 8,
        'svhn': 0.24 / 4,
        'malaria': 0.24 / 4,
    },
    'bim': {
        'cifar10': 0.13 / 2,
        'cifar100': 0.13 / 4,
        'svhn': 0.13 / 2,
        'malaria': 0.13 / 2,
    },
    'deepfool': {
        'cifar10': 0.25 / 4,
        'cifar100': 0.13 / 4,
        'svhn': 0.126,
        'malaria': 0.126,
    },
    'cwl2': {
        'cifar10': 0.05 / 2,
        'cifar100': 0.05 / 2,
        'svhn': 0.05 / 1,
        'malaria': 0.05 / 1,
    },
}

MIN_PIXEL = -2.42906570435
MAX_PIXEL = 2.75373125076


def _str2bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() not in ('false', '0', 'no', 'off')


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--model',
        required=True,
        help='resnet | resnet34 | densenet | resnet18 | densenet121 | vgg16 | vgg19',
    )
    parser.add_argument(
        '--dataset',
        required=True,
        help='cifar10 | cifar100 | svhn | malaria',
    )
    parser.add_argument(
        '--attack',
        required=True,
        help='all | fgsm | bim | deepfool | cwl2',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=200,
        metavar='N',
        help='batch size for data loader',
    )
    parser.add_argument('--data_path', default='./data', help='data path')
    parser.add_argument('--verbose', type=_str2bool, default=True, help='verbosity')
    parser.add_argument('--gpu', type=int, default=0, help='gpu index (-1 forces CPU)')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(args)

    set_seed(args.seed)
    device = get_device(args.gpu)
    os.makedirs(SAVE_PATH, exist_ok=True)

    num_classes = get_num_classes(args.dataset)
    _, loader = data_loader.getTargetDataSet(args.dataset, args.batch_size, args.data_path)

    model = models.get_model(args.model, num_classes=num_classes)
    net_path = os.path.join(NET_PATH, f'{args.model}_{args.dataset}.pth')
    check_pretrained_path(net_path, args.model, args.dataset)
    state_dict = safe_torch_load(net_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)

    attacks = ADVERSARIAL if args.attack == "all" else [args.attack]
    for attack in attacks:
        applyAttack(
            attack=attack,
            model=model,
            loader=loader,
            num_classes=num_classes,
            dataset_name=args.dataset,
            verbose=args.verbose,
            device=device,
            model_name=args.model,
            save_root=SAVE_PATH,
        )


def applyAttack(
    attack,
    model,
    loader,
    num_classes,
    dataset_name='cifar10',
    verbose=True,
    device=None,
    model_name='resnet34',
    save_root=SAVE_PATH,
    cw_max_iter=100,
):
    if verbose:
        print(">> Applying attack", attack, "on dataset", dataset_name)

    target_device = device if device is not None else get_model_device(model)
    model.to(target_device)
    model.eval()

    adv_noise = ADV_NOISE[attack]
    random_noise_size = RANDOM_NOISE_SIZE[attack][dataset_name]

    clean_batches = []
    label_batches = []
    noisy_batches = []
    adv_batches = []

    correct, adv_correct, noise_correct = 0, 0, 0
    total, generated_noise = 0, 0.0

    criterion = nn.CrossEntropyLoss().to(target_device)

    selected_list = []
    selected_index = 0

    for data, target in tqdm.tqdm(loader, desc=attack, disable=not verbose):
        data = data.to(target_device)
        target_dev = target.to(target_device)

        with torch.no_grad():
            output = model(data)

        pred = output.detach().max(1)[1]
        equal_flag = pred.eq(target_dev).cpu()
        correct += equal_flag.sum().item()

        noisy_data = torch.add(data.detach(), torch.randn_like(data), alpha=random_noise_size)
        noisy_data = torch.clamp(noisy_data, MIN_PIXEL, MAX_PIXEL)

        clean_batches.append(data.detach().cpu())
        label_batches.append(target.detach().cpu())
        noisy_batches.append(noisy_data.detach().cpu())

        # generate adversarial examples
        model.zero_grad()
        inputs = data.detach().clone().requires_grad_(True)
        output = model(inputs)
        loss = criterion(output, target_dev)
        loss.backward()

        if attack == 'fgsm':
            gradient = adversary.fgsm(inputs)
            adv_data = torch.add(inputs.detach(), gradient, alpha=adv_noise)
        elif attack == 'bim':
            gradient = adversary.bim(
                inputs, target_dev, model, criterion, adv_noise, MIN_PIXEL, MAX_PIXEL
            )
            adv_data = torch.add(inputs.detach(), gradient, alpha=adv_noise)
        elif attack == 'deepfool':
            _, adv_data = adversary.deepfool(
                model,
                data.detach().clone(),
                target.detach().cpu(),
                num_classes,
                step_size=adv_noise[dataset_name],
                train_mode=False,
            )
            adv_data = adv_data.to(target_device)
        elif attack == 'cwl2':
            _, adv_data = adversary.cw(
                model,
                data.detach().clone(),
                target.detach().cpu(),
                1.0,
                'l2',
                crop_frac=1.0,
                max_iter=cw_max_iter,
            )
            adv_data = adv_data.to(target_device)
        else:
            raise ValueError(f"Unsupported attack '{attack}'. Expected one of: {', '.join(ADVERSARIAL)}.")

        adv_data = torch.clamp(adv_data, MIN_PIXEL, MAX_PIXEL)

        temp_noise_max = torch.abs((data.detach() - adv_data).view(adv_data.size(0), -1))
        temp_noise_max, _ = torch.max(temp_noise_max, dim=1)
        generated_noise += torch.sum(temp_noise_max).item()

        adv_batches.append(adv_data.detach().cpu())

        with torch.no_grad():
            output_adv = model(adv_data)
            output_noise = model(noisy_data)

        pred_adv = output_adv.detach().max(1)[1]
        equal_flag_adv = pred_adv.eq(target_dev).cpu()
        adv_correct += equal_flag_adv.sum().item()

        pred_noise = output_noise.detach().max(1)[1]
        equal_flag_noise = pred_noise.eq(target_dev).cpu()
        noise_correct += equal_flag_noise.sum().item()

        for i in range(data.size(0)):
            if equal_flag[i].item() and equal_flag_noise[i].item() and not equal_flag_adv[i].item():
                selected_list.append(selected_index)
            selected_index += 1

        total += data.size(0)

    clean_data_tot = torch.cat(clean_batches, dim=0)
    adv_data_tot = torch.cat(adv_batches, dim=0)
    noisy_data_tot = torch.cat(noisy_batches, dim=0)
    label_tot = torch.cat(label_batches, dim=0)

    selected_idx = torch.tensor(selected_list, dtype=torch.long)
    clean_data_tot = torch.index_select(clean_data_tot, 0, selected_idx)
    adv_data_tot = torch.index_select(adv_data_tot, 0, selected_idx)
    noisy_data_tot = torch.index_select(noisy_data_tot, 0, selected_idx)
    label_tot = torch.index_select(label_tot, 0, selected_idx)

    save_dir = os.path.join(save_root, f'{model_name}_{dataset_name}')
    os.makedirs(save_dir, exist_ok=True)
    torch.save(clean_data_tot, os.path.join(save_dir, f'clean_data_{model_name}_{dataset_name}_{attack}.pth'))
    torch.save(adv_data_tot, os.path.join(save_dir, f'adv_data_{model_name}_{dataset_name}_{attack}.pth'))
    torch.save(noisy_data_tot, os.path.join(save_dir, f'noisy_data_{model_name}_{dataset_name}_{attack}.pth'))
    torch.save(label_tot, os.path.join(save_dir, f'label_{model_name}_{dataset_name}_{attack}.pth'))

    if total > 0:
        print('Adversarial Noise:({:.2f})\n'.format(generated_noise / total))
        print('Final Accuracy: {}/{} ({:.2f}%)\n'.format(correct, total, 100. * correct / total))
        print('Adversarial Accuracy: {}/{} ({:.2f}%)\n'.format(adv_correct, total, 100. * adv_correct / total))
        print('Noisy Accuracy: {}/{} ({:.2f}%)\n'.format(noise_correct, total, 100. * noise_correct / total))

    return {
        'clean_count': clean_data_tot.size(0),
        'total': total,
        'save_dir': save_dir,
    }


if __name__ == '__main__':
    main()
