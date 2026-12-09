# Copyright (c) 2017-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F

import lib.tvm as minimize_tv
import lib.util as util
from lib.transforms import Crop
from utils_modern import get_model_device

try:
    import torchvision.transforms as trans
except ImportError:
    trans = None


class FGSMode(Enum):
    CARLINI = 'carlini'
    LOGIT = 'logit'

    @classmethod
    def has_value(cls, value):
        return any(value == item.value for item in cls)

    def __str__(self):
        return str(self.value)


# computes robustness, MSSIM, and success rate
def compute_stats(all_inputs, all_outputs, status):
    ssim = None
    all_inputs = all_inputs.reshape(all_inputs.size(0), -1)
    all_outputs = all_outputs.reshape(all_outputs.size(0), -1)
    diff = (all_inputs - all_outputs).norm(2, 1)
    diff = diff.div(all_inputs.norm(2, 1).clamp(min=1e-12))
    n_succ = status.eq(1).sum().item()
    n_fail = status.eq(-1).sum().item()
    denom = float(n_succ + n_fail)
    return (diff.mean().item(), ssim, float(n_succ) / denom if denom > 0 else 0.0)


# Implementing fast gradient sign
# Goodfellow et al. - Explaining and harnessing adversarial examples
# Use logit mode if computing loss w.r.t. output scores rather than softmax
def fgs(model, input, target, step_size=0.1, train_mode=False, mode=None, verbose=True):
    device = get_model_device(model)
    if mode:
        assert FGSMode.has_value(mode)
    if train_mode:
        model.train()
    else:
        model.eval()
    model.zero_grad()

    input_var = input.detach().clone().to(device).requires_grad_(True)
    output = model(input_var)
    cpu_targets = target.detach().cpu()
    target_dev = target.detach().to(device, non_blocking=(device.type == 'cuda'))

    _, pred = output.detach().cpu().max(1)
    pred = pred.reshape(-1)
    corr = pred.eq(cpu_targets)

    if mode == str(FGSMode.CARLINI):
        output = output.mul(-1).add(1).log()
        criterion = torch.nn.NLLLoss()
    elif mode == str(FGSMode.LOGIT):
        criterion = torch.nn.NLLLoss()
    else:
        criterion = torch.nn.CrossEntropyLoss()
    criterion = criterion.to(device)

    loss = criterion(output, target_dev)
    loss.backward()
    grad_sign = input_var.grad.detach().sign()

    with torch.no_grad():
        input_var2 = input_var + step_size * grad_sign
        output2 = model(input_var2)
    _, pred2 = output2.detach().cpu().max(1)
    pred2 = pred2.reshape(-1)

    status = torch.zeros(input_var.size(0), dtype=torch.long)
    status[corr] = 2 * pred[corr].ne(pred2[corr]).long() - 1
    return (status, step_size * grad_sign.cpu())


# uses line search to find the first step size that reaches desired robustness
def fgs_search(model, input, target, r, rb=0.9, precision=2,
               a=-10.0, b=0.0, batch_size=25, verbose=True):
    device = get_model_device(model)
    opt_exp = b
    succ = torch.zeros(input.size(0), dtype=torch.bool)
    for i in range(precision):
        if i == 0:
            lower = a
        else:
            lower = opt_exp - pow(10, 1 - i)
        exponents = torch.arange(lower, opt_exp, pow(10, -i))
        for exponent in exponents:
            exp_val = float(exponent.item())
            step_size = pow(2, exp_val)
            succ = torch.zeros(input.size(0), dtype=torch.bool)
            dataset = torch.utils.data.TensorDataset(input + step_size * r, target)
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            count = 0
            with torch.no_grad():
                for x, y in dataloader:
                    output = model(x.to(device))
                    _, pred = output.detach().cpu().max(1)
                    pred = pred.reshape(-1)
                    succ[count:(count + x.size(0))] = pred.ne(y)
                    count = count + x.size(0)
            success_rate = succ.float().mean().item()
            if verbose:
                print('step size = %1.4f,  success rate = %1.4f'
                      % (step_size, success_rate))
            if success_rate >= rb:
                opt_exp = exp_val
                break
    return (succ, pow(2, opt_exp))


def fgs_compute_status(model, inputs, outputs, targets, status,
                       batch_size=25, threshold=0.9, verbose=True):
    all_idx = torch.arange(0, status.size(0), dtype=torch.long)
    corr = all_idx[status.ne(0)]
    r = outputs - inputs
    succ, eps = fgs_search(
        model, inputs[corr], targets[corr], r[corr], rb=threshold,
        batch_size=batch_size, verbose=verbose)
    succ = succ.long()
    status[corr] = 2 * succ - 1
    return (status, eps)


# Implements iterative fast gradient sign
def ifgs(model, input, target, max_iter=10, step_size=0.01, train_mode=False,
         mode=None, verbose=True):
    if train_mode:
        model.train()
    else:
        model.eval()
    pred = util.get_labels(model, input)
    corr = pred.eq(target.detach().cpu())
    r = torch.zeros_like(input)
    for _ in range(max_iter):
        _, ri = fgs(
            model, input, target, step_size, train_mode, mode, verbose=verbose)
        ri_dev = ri.to(input.device)
        r = r + ri_dev
        input = input + ri_dev
    pred_xp = util.get_labels(model, input + r)
    status = torch.zeros(input.size(0), dtype=torch.long)
    status[corr] = 2 * pred[corr].ne(pred_xp[corr]).long() - 1
    return (status, r)


# computes DeepFool for a single input image
def deepfool_single(model, imgs, target, n_classes, train_mode, max_iter=50,
                    step_size=0.1, batch_size=10, labels=None, verbose=False):
    device = get_model_device(model)
    if train_mode:
        model.train()
    else:
        model.eval()

    cpu_targets = int(target.item()) if torch.is_tensor(target) else int(target)
    imgs_t = imgs.detach().clone().to(device)
    imgs_var2 = imgs_t.clone()
    criterion = torch.nn.NLLLoss().to(device)
    pred2 = cpu_targets

    for m in range(max_iter):
        imgs_var_in = imgs_var2.unsqueeze(0)
        imgs_batch = imgs_var_in.repeat(n_classes, 1, 1, 1)
        grad_input = torch.zeros_like(imgs_batch)

        with torch.no_grad():
            output = model(imgs_var_in)

        model.zero_grad()
        imgs_var_batch = imgs_batch.detach().clone().requires_grad_(True)
        output_batch = model(imgs_var_batch)
        _idx = torch.arange(0, n_classes, dtype=torch.long, device=device)
        loss_batch = criterion(output_batch, _idx)
        loss_batch.backward()

        grad_input.index_copy_(0, _idx, -imgs_var_batch.grad.detach())
        f = output - output[0, cpu_targets].expand_as(output)
        w = grad_input - grad_input[cpu_targets].expand_as(grad_input)
        w_norm = w.view(n_classes, -1).norm(2, 1).clamp(min=1e-12)
        ratio = torch.abs(f).div(w_norm).detach()
        ratio[0, cpu_targets] = float('inf')

        min_ratio, min_idx = ratio.min(1)
        min_w = w[min_idx[0]]
        min_norm = w_norm[min_idx[0]].item()
        min_ratio_val = min_ratio[0].item()
        ri = (min_ratio_val / min_norm) * step_size * min_w

        imgs_var2 = imgs_var2 + ri
        imgs_var_in = imgs_var2.unsqueeze(0)
        with torch.no_grad():
            output2 = model(imgs_var_in)
        pred2 = int(output2.detach().cpu().max(1)[1].reshape(-1)[0].item())

        diff = (torch.norm(imgs_t - imgs_var2) / torch.norm(imgs_t).clamp(min=1e-12)).item()
        if verbose:
            print('iteration ' + str(m + 1) +
                  ': perturbation norm ratio = ' + str(diff))
        if pred2 != cpu_targets:
            if verbose:
                if labels:
                    print('old label = %s, new label = %s' % (labels[cpu_targets],
                                                                labels[pred2]))
                else:
                    print('old label = %d, new label = %d' % (cpu_targets, pred2))
            break

    return (pred2 != cpu_targets, imgs_var2.detach().cpu())


# Implements DeepFool for a batch of examples
def deepfool(model, input, target, n_classes, train_mode=False, max_iter=5,
             step_size=0.1, batch_size=25, labels=None):
    pred = util.get_labels(model, input)
    target_cpu = target.detach().cpu()
    status = torch.zeros(input.size(0), dtype=torch.long)
    r = torch.zeros_like(input.detach().cpu())
    for i in range(input.size(0)):
        status[i], r[i] = deepfool_single(
            model, input[i], target_cpu[i], n_classes, train_mode,
            max_iter, step_size, batch_size, labels)
    status = 2 * status - 1
    status[pred.ne(target_cpu)] = 0
    return (status, r.to(input.device))


# Implements universal adversarial perturbations
def universal(model, input, target, n_classes, max_val=0.1, train_mode=False,
              max_iter=10, step_size=0.1, batch_size=25, data_dir=None, r=None,
              verbose=True):
    device = get_model_device(model)
    pred = util.get_labels(model, input)
    if r is None:
        r = torch.zeros_like(input[0])
    perm = torch.randperm(input.size(0))
    for i in range(input.size(0)):
        idx = perm[i]
        if verbose:
            print('sample %d: index %d' % (i + 1, idx.item()))
        x_adv = (input[idx] + r).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(x_adv)
        _, pred_adv = output.detach().cpu().max(1)
        pred_adv = pred_adv.reshape(-1)[0].item()
        if pred[idx].item() == pred_adv:
            succ, ri = deepfool_single(
                model, input[idx] + r, pred[idx], n_classes, train_mode, max_iter,
                step_size, batch_size, data_dir)
            if succ:
                r = (r + ri.to(r.device)).clamp(-max_val, max_val)
    x = input + r.expand_as(input)
    pred_xp = util.get_labels(model, x)
    target_cpu = target.detach().cpu()
    status = 2 * pred_xp.ne(target_cpu).long() - 1
    status[pred.ne(target_cpu)] = 0
    return (status, r)


# Implements Carlini-Wagner's L2 and Linf attacks
def cw(model, input, target, weight, loss_str, bound=0, tv_weight=0,
       max_iter=100, step_size=0.01, kappa=0, p=2, crop_frac=1.0, drop_rate=0.0,
       train_mode=False, verbose=False):
    device = get_model_device(model)
    if train_mode:
        model.train()
    else:
        model.eval()

    pred = util.get_labels(model, input)
    target_cpu = target.detach().cpu()
    corr = pred.eq(target_cpu)

    input_dev = input.detach().to(device)
    target_dev = target.detach().to(device)
    w = input_dev.clone().detach().requires_grad_(True)
    best_w = input_dev.clone().detach()
    best_loss = float('inf')
    optimizer = torch.optim.Adam([w], lr=step_size)
    input_vec = input_dev.reshape(input_dev.size(0), -1)

    if crop_frac < 1.0:
        if trans is None:
            raise ImportError("torchvision is required for CW cropping (crop_frac < 1.0).")
        to_pil = trans.ToPILImage()
        scale_up = trans.Resize((w.size(2), w.size(3)))
        scale_down = trans.Resize((int(crop_frac * w.size(2)), int(crop_frac * w.size(3))))
        to_tensor = trans.ToTensor()

    probs = util.get_probs(model, input_dev)
    _, top2 = probs.topk(2, 1)
    argmax = top2[:, 0].clone()
    for j in range(top2.size(0)):
        if argmax[j] == target_cpu[j]:
            argmax[j] = top2[j, 1]
    argmax = argmax.to(device)

    for i in range(max_iter):
        optimizer.zero_grad()
        model.zero_grad()

        if loss_str == 'l2':
            loss = torch.pow(w - input_dev, 2).sum()
        elif loss_str == 'linf':
            loss = torch.clamp((w - input_dev).abs() - bound, min=0).sum()
        else:
            raise ValueError('Unsupported loss: %s' % loss_str)
        recons_loss = loss.item()

        w_data = w.detach()
        if crop_frac < 1 and i % 3 == 1:
            locs = torch.zeros(w.size(0), 4, dtype=torch.long)
            w_in = torch.zeros_like(w_data).cpu()
            w_data_cpu = w_data.cpu()
            for m in range(w.size(0)):
                locs[m] = torch.LongTensor(Crop('random', crop_frac)(w_data_cpu[m]))
                w_cropped = w_data_cpu[
                    m,
                    :,
                    locs[m][0]:(locs[m][0] + locs[m][2]),
                    locs[m][1]:(locs[m][1] + locs[m][3]),
                ]
                minimum = w_cropped.min()
                maximum = (w_cropped.max() - minimum).clamp(min=1e-12)
                w_in[m] = to_tensor(scale_up(to_pil((w_cropped - minimum) / maximum)))
                w_in[m] = w_in[m] * maximum + minimum
            w_in = w_in.to(device).detach().requires_grad_(True)
        else:
            w_in = w_data.clone().detach().requires_grad_(True)

        if drop_rate == 0:
            output = model(w_in)
        else:
            output = model(F.dropout(w_in, p=drop_rate, training=model.training))

        for j in range(output.size(0)):
            loss = loss + weight * torch.clamp(
                output[j, target_dev[j]] - output[j, argmax[j]] + kappa, min=0)
        adv_loss = loss.item() - recons_loss
        loss.backward()

        with torch.no_grad():
            if w.grad is None:
                w.grad = torch.zeros_like(w)
            if crop_frac < 1 and i % 3 == 1:
                grad_full = torch.zeros_like(w_data).cpu()
                grad_cpu = w_in.grad.detach().cpu()
                for m in range(w.size(0)):
                    minimum = grad_cpu[m].min()
                    maximum = (grad_cpu[m].max() - minimum).clamp(min=1e-12)
                    grad_m = to_tensor(scale_down(
                        to_pil((grad_cpu[m] - minimum) / maximum)))
                    grad_m = grad_m * maximum + minimum
                    grad_full[
                        m,
                        :,
                        locs[m][0]:(locs[m][0] + locs[m][2]),
                        locs[m][1]:(locs[m][1] + locs[m][3]),
                    ] = grad_m
                w.grad.add_(grad_full.to(device))
            else:
                w.grad.add_(w_in.grad.detach())

            tv_loss = 0.0
            if tv_weight > 0:
                w_cpu = w.detach().cpu().numpy()
                input_np = input_dev.detach().cpu().numpy()
                for j in range(output.size(0)):
                    for k in range(3):
                        tv_loss += tv_weight * minimize_tv.tv(
                            w_cpu[j, k] - input_np[j, k], p)
                        grad = tv_weight * torch.from_numpy(
                            minimize_tv.tv_dx(w_cpu[j, k] - input_np[j, k], p))
                        w.grad[j, k].add_(grad.to(device=device, dtype=w.dtype))

        optimizer.step()
        total_loss = loss.item() + tv_loss

        output_vec = w.detach()
        preds = util.get_labels(model, output_vec)
        output_vec = output_vec.reshape(output_vec.size(0), -1)
        diff = (input_vec - output_vec).norm(2, 1)
        diff = diff.div(input_vec.norm(2, 1).clamp(min=1e-12))
        rb = diff.mean().item()
        sr = float(preds.ne(target_cpu).sum().item()) / target_cpu.size(0)
        if verbose:
            print('iteration %d: loss = %f, %s_loss = %f, '
                  'adv_loss = %f, tv_loss = %f' % (
                      i + 1, total_loss, loss_str, recons_loss, adv_loss, tv_loss))
            print('robustness = %f, success rate = %f' % (rb, sr))
        if total_loss < best_loss:
            best_loss = total_loss
            best_w = w.detach().clone()

    pred_xp = util.get_labels(model, best_w)
    status = torch.zeros(input.size(0), dtype=torch.long)
    status[corr] = 2 * pred[corr].ne(pred_xp[corr]).long() - 1
    return (status, best_w.detach().to(input.device))


def fgsm(inputs):
    """Gradient sign adjustment normalized by CIFAR-10 channel std."""
    gradient = torch.ge(inputs.grad.detach(), 0)
    gradient = (gradient.float() - 0.5) * 2.0
    std = torch.tensor(
        [0.2023, 0.1994, 0.2010],
        device=gradient.device,
        dtype=gradient.dtype,
    ).view(1, 3, 1, 1)
    return gradient / std


def bim(inputs, target, model, criterion, adv_noise, min_val, max_val):
    """Basic Iterative Method (BIM) gradient adjustment."""
    device = inputs.device
    target_dev = target.to(device)
    std = torch.tensor(
        [0.2023, 0.1994, 0.2010],
        device=device,
        dtype=inputs.dtype,
    ).view(1, 3, 1, 1)

    gradient = torch.sign(inputs.grad.detach())
    cur_inputs = inputs.detach()
    for _ in range(5):
        adv_inputs = torch.add(cur_inputs, gradient, alpha=adv_noise)
        adv_inputs = torch.clamp(adv_inputs, min=min_val, max=max_val).detach().requires_grad_(True)
        model.zero_grad()
        output = model(adv_inputs)
        loss = criterion(output, target_dev)
        loss.backward()
        gradient = torch.sign(adv_inputs.grad.detach()) / std
        cur_inputs = adv_inputs.detach()
    return gradient


class _MahalanobisLoss(nn.Module):
    def __init__(self):
        super(_MahalanobisLoss, self).__init__()

    def forward(self, feature, mean, inverse_cov):
        zero_f = feature - mean
        mahalanobis_loss = torch.mm(torch.mm(zero_f, inverse_cov), zero_f.t()).diag()
        return torch.mean(mahalanobis_loss)


class _MahalanobisEnsembleLoss(nn.Module):
    def __init__(self):
        super(_MahalanobisEnsembleLoss, self).__init__()

    def forward(self, feature, mean, inverse_cov, weight, top2_index):
        mahalanobis_loss = 0.0
        for i in range(len(mean)):
            dev = feature[i].device
            final_mean = mean[i].to(dev).index_select(0, top2_index.to(dev))
            zero_f = feature[i] - final_mean
            temp_loss = torch.mm(torch.mm(zero_f, inverse_cov[i].to(dev)), zero_f.t()).diag()
            mahalanobis_loss = mahalanobis_loss + weight[i] * torch.mean(temp_loss)
        return mahalanobis_loss


def attacking_mahalanobis(
    model, input, target, weight, loss_str, sample_mean, inv_sample_conv, index,
    bound=0, max_iter=100, step_size=0.01, kappa=0, p=2, drop_rate=0.0,
    train_mode=False, verbose=False,
):
    device = get_model_device(model)
    if train_mode:
        model.train()
    else:
        model.eval()

    pred = util.get_labels(model, input)
    target_cpu = target.detach().cpu()
    corr = pred.eq(target_cpu)

    input_dev = input.detach().to(device)
    target_dev = target.detach().to(device)
    w = input_dev.clone().detach().requires_grad_(True)
    best_w = input_dev.clone().detach()
    best_loss = float('inf')
    optimizer = torch.optim.Adam([w], lr=step_size)
    input_vec = input_dev.reshape(input_dev.size(0), -1)

    probs = util.get_probs(model, input_dev)
    _, top2 = probs.topk(2, 1)
    argmax = top2[:, 0].clone()
    top2_index = top2[:, 1].to(device)
    for j in range(top2.size(0)):
        if argmax[j] == target_cpu[j]:
            argmax[j] = top2[j, 1]
    argmax = argmax.to(device)

    mahalanobis_criterion = _MahalanobisLoss().to(device)
    total_mean = sample_mean[index].to(device)
    final_mean = total_mean.index_select(0, top2_index).detach()
    final_covariance = inv_sample_conv[index].to(device).detach()

    for i in range(max_iter):
        optimizer.zero_grad()
        model.zero_grad()

        if loss_str == 'l2':
            loss = torch.pow(w - input_dev, 2).sum()
        elif loss_str == 'linf':
            loss = torch.clamp((w - input_dev).abs() - bound, min=0).sum()
        else:
            raise ValueError('Unsupported loss: %s' % loss_str)
        recons_loss = loss.item()

        w_in = w.detach().clone().requires_grad_(True)
        output, out_features = model.feature_list(w_in)
        for j in range(len(out_features)):
            out_features[j] = out_features[j].view(out_features[j].size(0), out_features[j].size(1), -1)
            out_features[j] = torch.mean(out_features[j], 2)

        for j in range(output.size(0)):
            loss = loss + weight * torch.clamp(
                output[j, target_dev[j]] - output[j, argmax[j]] + kappa, min=0)
        OOD_out = out_features[index]
        _ = mahalanobis_criterion(OOD_out, final_mean, final_covariance)

        adv_loss = loss.item() - recons_loss
        loss.backward()

        with torch.no_grad():
            if w.grad is None:
                w.grad = torch.zeros_like(w)
            w.grad.add_(w_in.grad.detach())

        optimizer.step()
        total_loss = loss.item()

        output_vec = w.detach()
        preds = util.get_labels(model, output_vec)
        output_vec = output_vec.reshape(output_vec.size(0), -1)
        diff = (input_vec - output_vec).norm(2, 1)
        diff = diff.div(input_vec.norm(2, 1).clamp(min=1e-12))
        rb = diff.mean().item()
        sr = float(preds.ne(target_cpu).sum().item()) / target_cpu.size(0)
        if verbose:
            print('iteration %d: loss = %f, %s_loss = %f, adv_loss = %f' % (
                i + 1, total_loss, loss_str, recons_loss, adv_loss))
            print('robustness = %f, success rate = %f' % (rb, sr))
        if total_loss < best_loss:
            best_loss = total_loss
            best_w = w.detach().clone()

    pred_xp = util.get_labels(model, best_w)
    status = torch.zeros(input.size(0), dtype=torch.long)
    status[corr] = 2 * pred[corr].ne(pred_xp[corr]).long() - 1
    return (status, best_w.detach().to(input.device))


def attacking_mahalanobis_all(
    model, input, target, weight, loss_str, sample_mean, inv_sample_conv, ensemble_weight,
    bound=0, max_iter=100, step_size=0.01, kappa=0, p=2, drop_rate=0.0,
    train_mode=False, verbose=False,
):
    device = get_model_device(model)
    if train_mode:
        model.train()
    else:
        model.eval()

    pred = util.get_labels(model, input)
    target_cpu = target.detach().cpu()
    corr = pred.eq(target_cpu)

    input_dev = input.detach().to(device)
    target_dev = target.detach().to(device)
    w = input_dev.clone().detach().requires_grad_(True)
    best_w = input_dev.clone().detach()
    best_loss = float('inf')
    optimizer = torch.optim.Adam([w], lr=step_size)
    input_vec = input_dev.reshape(input_dev.size(0), -1)

    probs = util.get_probs(model, input_dev)
    _, top2 = probs.topk(2, 1)
    argmax = top2[:, 0].clone()
    top2_index = top2[:, 1].to(device)
    for j in range(top2.size(0)):
        if argmax[j] == target_cpu[j]:
            argmax[j] = top2[j, 1]
    argmax = argmax.to(device)

    mahalanobis_criterion = _MahalanobisEnsembleLoss().to(device)
    for i in range(max_iter):
        optimizer.zero_grad()
        model.zero_grad()

        if loss_str == 'l2':
            loss = torch.pow(w - input_dev, 2).sum()
        elif loss_str == 'linf':
            loss = torch.clamp((w - input_dev).abs() - bound, min=0).sum()
        else:
            raise ValueError('Unsupported loss: %s' % loss_str)
        recons_loss = loss.item()

        w_in = w.detach().clone().requires_grad_(True)
        output, out_features = model.feature_list(w_in)
        for j in range(len(out_features)):
            out_features[j] = out_features[j].view(out_features[j].size(0), out_features[j].size(1), -1)
            out_features[j] = torch.mean(out_features[j], 2)

        for j in range(output.size(0)):
            loss = loss + weight * torch.clamp(
                output[j, target_dev[j]] - output[j, argmax[j]] + kappa, min=0)
        _ = mahalanobis_criterion(out_features, sample_mean, inv_sample_conv, ensemble_weight, top2_index)

        adv_loss = loss.item() - recons_loss
        loss.backward()

        with torch.no_grad():
            if w.grad is None:
                w.grad = torch.zeros_like(w)
            w.grad.add_(w_in.grad.detach())

        optimizer.step()
        total_loss = loss.item()

        output_vec = w.detach()
        preds = util.get_labels(model, output_vec)
        output_vec = output_vec.reshape(output_vec.size(0), -1)
        diff = (input_vec - output_vec).norm(2, 1)
        diff = diff.div(input_vec.norm(2, 1).clamp(min=1e-12))
        rb = diff.mean().item()
        sr = float(preds.ne(target_cpu).sum().item()) / target_cpu.size(0)
        if verbose:
            print('iteration %d: loss = %f, %s_loss = %f, adv_loss = %f' % (
                i + 1, total_loss, loss_str, recons_loss, adv_loss))
            print('robustness = %f, success rate = %f' % (rb, sr))
        if total_loss < best_loss:
            best_loss = total_loss
            best_w = w.detach().clone()

    pred_xp = util.get_labels(model, best_w)
    status = torch.zeros(input.size(0), dtype=torch.long)
    status[corr] = 2 * pred[corr].ne(pred_xp[corr]).long() - 1
    return (status, best_w.detach().to(input.device))


# random signs
def rand_sign(model, input, target, step_size, num_bins=100):
    device = get_model_device(model)
    x = input.detach().to(device)
    target_cpu = target.detach().cpu()

    with torch.no_grad():
        output = model(x)
    _, pred = output.detach().cpu().max(1)
    pred = pred.reshape(-1)
    corr = pred.eq(target_cpu)

    P = torch.full((input.size(0), num_bins), 0.5)
    sign = 2 * torch.bernoulli(P) - 1
    H = torch.rand(input.size())
    H = (H * num_bins).floor().int()
    r = torch.zeros(input.size())
    for i in range(input.size(0)):
        for j in range(num_bins):
            r[i][H[i].eq(j)] = sign[i, j]

    with torch.no_grad():
        xp = x + step_size * r.to(device)
        output_xp = model(xp)
    _, pred_xp = output_xp.detach().cpu().max(1)
    pred_xp = pred_xp.reshape(-1)

    status = torch.zeros(x.size(0), dtype=torch.long)
    status[corr] = 2 * pred[corr].ne(pred_xp[corr]).long() - 1
    return (status, step_size * r)
