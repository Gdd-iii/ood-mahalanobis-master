"""
Written 2020 by Irena Gao

Evaluates individual layer Mahalanobis score accuracies for an (in-dataset, out-dataset) pair
using a simple threshold detector.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics

ADVERSARIAL = ["fgsm", "deepfool", "bim", "cwl2"]
PLOT_X = np.linspace(0, 1, 100)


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
        '--test_noise',
        type=float,
        default=0.01,
        metavar='eta',
        help='noise magnitude added to test inputs',
    )
    parser.add_argument(
        '--score_path',
        default='./output/scores/',
        help='path where npy score files are saved',
    )
    parser.add_argument('--verbose', type=_str2bool, default=True, help='verbosity')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(args)

    save_path = os.path.join('./output/accuracy', f'{args.model}_{args.in_data}')
    os.makedirs(save_path, exist_ok=True)

    engine = MahalanobisEvaluator(
        in_data=args.in_data,
        save_path=save_path,
        load_path=args.score_path,
        test_noise=args.test_noise,
        model_name=args.model,
    )

    if args.out_data == "all":
        for out_data in ["svhn", "imagenet_resize", "lsun_resize"]:
            engine.eval(out_data)
        for out_data in ADVERSARIAL:
            engine.eval(out_data)
    else:
        engine.eval(args.out_data)

    print(engine.tnr_at_tpr95)
    print(engine.auroc)


class MahalanobisEvaluator:
    """Class to evaluate accuracies for Mahalanobis scores on ONE fixed in-set."""

    def __init__(
        self,
        in_data,
        save_path,
        load_path='./output/scores/',
        test_noise=0.01,
        model_name='resnet',
    ):
        self.in_data = in_data
        self.test_noise = test_noise
        self.save_path = save_path
        self.model_name = model_name
        self.load_path = os.path.join(load_path, f'{model_name}_{in_data}')
        os.makedirs(self.save_path, exist_ok=True)

        in_file_path = os.path.join(
            self.load_path, f'Mahalanobis_{test_noise}_{in_data}_{in_data}.npy'
        )
        self.in_file = np.load(in_file_path)

        self.tnr_at_tpr95 = {}
        self.auroc = {}

    def eval(self, out_data):
        """Compute TNR@TPR95 and AUROC for scores generated on `(in_data, out_data)`."""
        out_file_path = os.path.join(
            self.load_path, f'Mahalanobis_{self.test_noise}_{self.in_data}_{out_data}.npy'
        )
        out_file = np.load(out_file_path)
        scores = np.vstack((self.in_file[:, :-1], out_file[:, :-1]))
        y = np.concatenate((self.in_file[:, -1], out_file[:, -1]))

        self.tnr_at_tpr95[out_data] = np.zeros(scores.shape[1])
        self.auroc[out_data] = np.zeros(scores.shape[1])
        for i in range(scores.shape[1]):
            fpr, tpr, _ = metrics.roc_curve(y, scores[:, i], pos_label=1)
            tnr = 1 - fpr

            fig = plt.figure()
            plt.plot(PLOT_X, -PLOT_X + 1)
            plt.plot(tnr, tpr)
            plt.title("In: {} Out: {} Layer: {}".format(self.in_data, out_data, i))
            plt.ylabel("TPR")
            plt.xlabel("TNR")
            plt.savefig(
                os.path.join(
                    self.save_path,
                    'roc_{}_{}_{}_{}.png'.format(self.test_noise, self.in_data, out_data, i),
                )
            )
            plt.close(fig)

            tpr95_pos_idx = np.abs(tpr - 0.95).argmin()
            self.tnr_at_tpr95[out_data][i] = tnr[tpr95_pos_idx]
            self.auroc[out_data][i] = metrics.roc_auc_score(y, scores[:, i])

        fig = plt.figure()
        plt.bar(np.arange(scores.shape[1]), self.auroc[out_data])
        plt.title("In: {} Out: {}".format(self.in_data, out_data))
        plt.xlabel("Layer Index")
        plt.ylabel("AUROC")
        plt.savefig(
            os.path.join(
                self.save_path,
                'bar_{}_{}_{}.png'.format(self.test_noise, self.in_data, out_data),
            )
        )
        plt.close(fig)


if __name__ == '__main__':
    main()
