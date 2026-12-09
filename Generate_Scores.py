"""
Adapted 2020 by Irena Gao
Forked from Kimin Lee: https://github.com/pokaxpoka/deep_Mahalanobis_detector

Generates Mahalanobis scores for an (in-dataset, out-dataset) pair.
"""

import argparse
import os

import numpy as np
import sklearn.covariance
import torch

import data_loader
import models
from utils_modern import (
    check_pretrained_path,
    get_device,
    get_num_classes,
    safe_torch_load,
    set_seed,
)

ADVERSARIAL = ["fgsm", "deepfool", "bim", "cwl2"]
OUT = ["malaria", "malaria2", "svhn", "cifar10", "cifar100", "imagenet_resize", "lsun_resize"]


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
        '--in_data',
        required=True,
        help='cifar10 | cifar100 | svhn | malaria',
    )
    parser.add_argument(
        '--out_data',
        required=True,
        help='all | svhn | imagenet_resize | lsun_resize | fgsm | bim',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=200,
        metavar='N',
        help='batch size for data loader',
    )
    parser.add_argument(
        '--test_noise',
        type=float,
        default=0.01,
        metavar='eta',
        help='noise magnitude added to test inputs',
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

    net_path = os.path.join('./pre_trained', f'{args.model}_{args.in_data}.pth')
    save_path = os.path.join('./output/scores', f'{args.model}_{args.in_data}')
    os.makedirs(save_path, exist_ok=True)

    engine = MahalanobisGenerator(
        in_data=args.in_data,
        net_path=net_path,
        save_path=save_path,
        batch_size=args.batch_size,
        model_name=args.model,
        data_path=args.data_path,
        test_noise=args.test_noise,
        verbose=args.verbose,
        device=device,
    )
    engine.train()

    if args.out_data == "all":
        for out_data in OUT:
            engine.test(out_data, False)
        for out_data in ADVERSARIAL:
            engine.test(out_data, True)
    else:
        engine.test(args.out_data, args.out_data in ADVERSARIAL)
        engine.test(args.in_data, False)


class MahalanobisGenerator:
    """Class to generate Mahalanobis scores for ONE fixed training set."""

    def __init__(
        self,
        in_data,
        net_path=None,
        save_path='./output/scores/',
        batch_size=200,
        model_name='resnet34',
        data_path='./data',
        test_noise=0.01,
        verbose=True,
        device=None,
        model=None,
        train_loader=None,
        in_test_loader=None,
        input_size=(3, 32, 32),
    ):
        self.in_data = in_data
        self.num_classes = get_num_classes(self.in_data)
        self.batch_size = batch_size
        self.save_path = save_path
        self.model_name = model_name
        self.data_path = data_path
        self.test_noise = test_noise
        self.verbose = verbose
        self.device = device if device is not None else get_device()
        self.sample_mean = None
        self.precision = None

        os.makedirs(self.save_path, exist_ok=True)

        if train_loader is None or in_test_loader is None:
            self.train_loader, self.in_test_loader = data_loader.getTargetDataSet(
                self.in_data, self.batch_size, self.data_path
            )
        else:
            self.train_loader = train_loader
            self.in_test_loader = in_test_loader

        if model is None:
            if net_path is None:
                raise ValueError("Either `net_path` or a pre-instantiated `model` must be provided.")
            self.model = models.get_model(self.model_name, num_classes=self.num_classes)
            check_pretrained_path(net_path, self.model_name, self.in_data)
            state_dict = safe_torch_load(net_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
        else:
            self.model = model

        self.model.to(self.device)
        self.model.eval()

        with torch.no_grad():
            temp_x = torch.rand(2, *input_size, device=self.device)
            temp_list = self.model.feature_list(temp_x)[1]

        self.num_layers = len(temp_list)
        self.activation_sizes = [layer.size(1) for layer in temp_list]

    def train(self):
        """Memorize class means and tied precision matrices for `in_data`."""
        if self.verbose:
            print(">> Training on in-dataset", self.in_data)

        self.sample_mean, self.precision = self._get_sample_stats()

    def test(
        self,
        data,
        adversarial=None,
        test_noise=None,
        test_loader=None,
        adv_path='./output/adversarial/',
    ):
        """Compute Mahalanobis scores for test set `(in_data, data)`."""
        if adversarial is None:
            adversarial = data in ADVERSARIAL
        if test_noise is None:
            test_noise = self.test_noise

        positive = data == self.in_data

        if test_loader is None:
            if positive:
                test_loader = self.in_test_loader
            elif not adversarial:
                test_loader = data_loader.getNonTargetDataSet(data, self.batch_size, self.data_path)

        if self.verbose:
            print(">> Testing on dataset", data)

        Mahalanobis_scores = np.array([])
        for i in range(self.num_layers):
            if self.verbose:
                print(">> Layer", i)

            if adversarial and test_loader is None:
                cur_loader = data_loader.getAdversarialDataSet(
                    data, self.model_name, self.in_data, self.batch_size,
                    adv_path=adv_path, device=self.device,
                )
            else:
                cur_loader = test_loader

            layer_scores = self._get_Mahalanobis_score(data, cur_loader, i, test_noise)
            layer_scores = np.expand_dims(layer_scores, axis=1)
            Mahalanobis_scores = (
                np.hstack((Mahalanobis_scores, layer_scores))
                if Mahalanobis_scores.size
                else layer_scores
            )

        Mahalanobis_labels = (
            np.ones(Mahalanobis_scores.shape[0])
            if positive
            else np.zeros(Mahalanobis_scores.shape[0])
        )
        Mahalanobis_labels = np.expand_dims(Mahalanobis_labels, axis=1)
        Mahalanobis_data = np.hstack((Mahalanobis_scores, Mahalanobis_labels))

        file_name = os.path.join(
            self.save_path,
            'Mahalanobis_%s_%s_%s.npy' % (str(test_noise), self.in_data, data),
        )

        if self.verbose:
            print(">> Writing cumulative results to", file_name)

        np.save(file_name, Mahalanobis_data)
        return Mahalanobis_data

    def _get_sample_stats(self):
        """Compute per-class sample means and tied precision matrices for `self.in_data`."""
        self.model.eval()
        group_lasso = sklearn.covariance.EmpiricalCovariance(assume_centered=False)
        correct, total = 0, 0

        list_features = [[[] for _ in range(self.num_classes)] for _ in range(self.num_layers)]

        with torch.no_grad():
            for data, target in self.train_loader:
                total += data.size(0)
                data = data.to(self.device)
                target_dev = target.to(self.device)

                output, out_features = self.model.feature_list(data)
                for i in range(self.num_layers):
                    out_features[i] = out_features[i].view(
                        out_features[i].size(0), out_features[i].size(1), -1
                    )
                    out_features[i] = torch.mean(out_features[i], dim=2)

                pred = output.detach().max(1)[1]
                correct += pred.eq(target_dev).sum().item()

                for i in range(data.size(0)):
                    label = int(target[i].item()) if torch.is_tensor(target[i]) else int(target[i])
                    for j, out in enumerate(out_features):
                        list_features[j][label].append(out[i].view(1, -1))

        if total > 0:
            print('\n Training Accuracy:({:.2f}%)\n'.format(100. * correct / total))

        merged_features = [[None for _ in range(self.num_classes)] for _ in range(self.num_layers)]
        sample_mean = []
        for i, size in enumerate(self.activation_sizes):
            temp_list = torch.zeros(self.num_classes, int(size), device=self.device)
            for j in range(self.num_classes):
                if list_features[i][j]:
                    merged = torch.cat(list_features[i][j], dim=0)
                    merged_features[i][j] = merged
                    temp_list[j] = torch.mean(merged, dim=0)
            sample_mean.append(temp_list)

        precision = []
        for k in range(self.num_layers):
            centered_parts = [
                merged_features[k][i] - sample_mean[k][i]
                for i in range(self.num_classes)
                if merged_features[k][i] is not None
            ]
            X = torch.cat(centered_parts, dim=0)
            group_lasso.fit(X.cpu().numpy())
            temp_precision = torch.from_numpy(group_lasso.precision_).float().to(self.device)
            precision.append(temp_precision)

        return sample_mean, precision

    def _get_Mahalanobis_score(self, test_name, test_loader, layer_index, magnitude):
        """Compute Mahalanobis confidence scores for `layer_index`."""
        self.model.eval()
        Mahalanobis = []

        std = torch.tensor(
            [0.2023, 0.1994, 0.2010],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)

        temp_file_name = os.path.join(
            self.save_path, 'confidence_Ga%s_%s.txt' % (str(layer_index), test_name)
        )
        with open(temp_file_name, 'w') as g:
            for data, _ in test_loader:
                data = data.detach().to(self.device).requires_grad_(True)
                self.model.zero_grad()

                out_features = self.model.intermediate_forward(data, layer_index)
                out_features = out_features.view(out_features.size(0), out_features.size(1), -1)
                out_features = torch.mean(out_features, dim=2)

                with torch.no_grad():
                    gaussian_scores = []
                    for i in range(self.num_classes):
                        batch_sample_mean = self.sample_mean[layer_index][i]
                        zero_f = out_features.detach() - batch_sample_mean
                        term_gau = -0.5 * torch.mm(
                            torch.mm(zero_f, self.precision[layer_index]), zero_f.t()
                        ).diag()
                        gaussian_scores.append(term_gau.view(-1, 1))
                    gaussian_score = torch.cat(gaussian_scores, dim=1)
                    sample_pred = gaussian_score.max(1)[1]

                batch_sample_mean = self.sample_mean[layer_index].index_select(0, sample_pred)
                zero_f = out_features - batch_sample_mean
                pure_gau = -0.5 * torch.mm(
                    torch.mm(zero_f, self.precision[layer_index]), zero_f.t()
                ).diag()
                loss = torch.mean(-pure_gau)
                loss.backward()

                gradient = torch.ge(data.grad.detach(), 0)
                gradient = (gradient.float() - 0.5) * 2.0
                gradient = gradient / std.to(dtype=gradient.dtype)
                tempInputs = torch.add(data.detach(), gradient, alpha=-magnitude)

                with torch.no_grad():
                    noise_out_features = self.model.intermediate_forward(tempInputs, layer_index)
                    noise_out_features = noise_out_features.view(
                        noise_out_features.size(0), noise_out_features.size(1), -1
                    )
                    noise_out_features = torch.mean(noise_out_features, dim=2)

                    noise_scores = []
                    for i in range(self.num_classes):
                        batch_sample_mean = self.sample_mean[layer_index][i]
                        zero_f = noise_out_features - batch_sample_mean
                        term_gau = -0.5 * torch.mm(
                            torch.mm(zero_f, self.precision[layer_index]), zero_f.t()
                        ).diag()
                        noise_scores.append(term_gau.view(-1, 1))
                    noise_gaussian_score = torch.cat(noise_scores, dim=1)
                    noise_gaussian_score, _ = torch.max(noise_gaussian_score, dim=1)

                scores_np = noise_gaussian_score.detach().cpu().numpy()
                Mahalanobis.extend(scores_np)

                for score_val in scores_np:
                    g.write("{}\n".format(float(score_val)))

        return np.asarray(Mahalanobis, dtype=np.float32)


if __name__ == '__main__':
    main()
