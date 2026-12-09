"""
Adapted 2020 by Irena Gao
Forked from Jiefeng Chen: https://github.com/jfc43/robust-ood-detection

Generates adversarial examples that target the Mahalanobis score mechanism / regressor.
"""

import torch
import torch.nn as nn


class MahalanobisLinfPGDAttack:
    """
    PGD Attack with order=Linf against the Mahalanobis logistic-regression detector.

    :param model: feature extractor network providing `intermediate_forward(x, layer_index)`.
    :param eps: maximum distortion (in pixel units out of 255).
    :param nb_iter: number of iterations.
    :param eps_iter: attack step size (in pixel units out of 255).
    :param rand_init: (optional bool) random initialization.
    :param clip_min: minimum value per input dimension.
    :param clip_max: maximum value per input dimension.
    :param in_distribution: whether target examples are treated as in-distribution (label 0) or OOD (label 1).
    """

    def __init__(
        self,
        model,
        eps=4.0,
        nb_iter=40,
        eps_iter=1.0,
        rand_init=True,
        clip_min=0.0,
        clip_max=1.0,
        in_distribution=False,
        num_classes=10,
        sample_mean=None,
        precision=None,
        num_output=4,
        regressor=None,
    ):
        self.eps = eps
        self.nb_iter = nb_iter
        self.eps_iter = eps_iter
        self.rand_init = rand_init
        self.in_distribution = in_distribution
        self.model = model
        self.loss_func = nn.CrossEntropyLoss()

        self.clip_min = clip_min
        self.clip_max = clip_max
        self.num_classes = num_classes
        self.num_output = num_output
        self.weight = [float(w) for w in regressor.coef_[0]]
        self.bias = float(regressor.intercept_[0])
        self.sample_mean = sample_mean
        self.precision = precision

    def compute_Mahalanobis_score(self, x):
        device = x.device
        Mahalanobis_out = []
        for layer_index in range(self.num_output):
            out_features = self.model.intermediate_forward(x, layer_index)
            out_features = out_features.view(out_features.size(0), out_features.size(1), -1)
            out_features = torch.mean(out_features, dim=2)

            layer_mean = self.sample_mean[layer_index].to(device)
            layer_prec = self.precision[layer_index].to(device)

            with torch.no_grad():
                gaussian_scores = []
                for i in range(self.num_classes):
                    batch_sample_mean = layer_mean[i]
                    zero_f = out_features.detach() - batch_sample_mean
                    term_gau = -0.5 * torch.mm(torch.mm(zero_f, layer_prec), zero_f.t()).diag()
                    gaussian_scores.append(term_gau.view(-1, 1))
                gaussian_score = torch.cat(gaussian_scores, dim=1)
                sample_pred = gaussian_score.max(1)[1]

            batch_sample_mean = layer_mean.index_select(0, sample_pred)
            zero_f = out_features - batch_sample_mean
            gaussian_score = -0.5 * torch.mm(torch.mm(zero_f, layer_prec), zero_f.t()).diag()

            Mahalanobis_out.append(gaussian_score)

        return Mahalanobis_out

    def perturb(self, x):
        """
        Given examples x, returns their adversarial counterparts with
        an attack length of eps.
        """
        device = x.device
        x_orig = x.detach().clone()

        if self.in_distribution:
            y = torch.zeros(x_orig.shape[0], dtype=torch.long, device=device)
        else:
            y = torch.ones(x_orig.shape[0], dtype=torch.long, device=device)

        delta = torch.zeros_like(x_orig)
        if self.rand_init:
            delta.uniform_(-1, 1)
            delta.mul_(self.eps)
            delta = delta.int().float()
            delta = (
                torch.clamp(x_orig + delta / 255.0, min=self.clip_min, max=self.clip_max)
                - x_orig
            ) * 255.0

        delta = nn.Parameter(delta)

        for _ in range(self.nb_iter):
            adv_x = x_orig + delta / 255.0
            scores = self.compute_Mahalanobis_score(adv_x)

            preds = torch.zeros_like(scores[0]) + self.bias
            for k in range(self.num_output):
                preds = preds + scores[k] * self.weight[k]

            probs = torch.sigmoid(preds)
            outputs = torch.stack((1.0 - probs, probs), dim=1)
            loss = self.loss_func(outputs, y)

            loss.backward()

            with torch.no_grad():
                grad_sign = delta.grad.sign()
                delta.add_(grad_sign, alpha=self.eps_iter)
                delta.copy_(delta.int().float())
                delta.clamp_(min=-self.eps, max=self.eps)
                delta.copy_(
                    (
                        torch.clamp(
                            x_orig + delta / 255.0,
                            min=self.clip_min,
                            max=self.clip_max,
                        )
                        - x_orig
                    ) * 255.0
                )
                delta.grad.zero_()

        adv_x = torch.clamp(
            x_orig + delta.detach() / 255.0,
            min=self.clip_min,
            max=self.clip_max,
        )
        return adv_x
