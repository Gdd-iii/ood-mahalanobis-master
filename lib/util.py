# Copyright (c) 2017-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import tempfile

import torch
import torch.nn.functional as F

from utils_modern import get_model_device, safe_torch_load

# constants:
CHECKPOINT_FILE = 'checkpoint.torch'


# function that measures top-k accuracy:
def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100. / batch_size))
    return res


# function that tries to load a checkpoint:
def load_checkpoint(checkpoint_folder, map_location=None):
    filename = os.path.join(checkpoint_folder, CHECKPOINT_FILE)
    if not os.path.exists(filename):
        return None
    return safe_torch_load(filename, map_location=map_location, weights_only=False)


# function that saves checkpoint:
def save_checkpoint(checkpoint_folder, state):
    if not os.path.isdir(checkpoint_folder):
        try:
            os.makedirs(checkpoint_folder)
        except BaseException:
            print('| WARNING: could not create directory %s' % checkpoint_folder)
    if not os.path.isdir(checkpoint_folder):
        return False

    try:
        with tempfile.NamedTemporaryFile(
                'wb', dir=checkpoint_folder, delete=False) as fwrite:
            tmp_filename = fwrite.name
            torch.save(state, fwrite.name)
        os.rename(tmp_filename, os.path.join(checkpoint_folder, CHECKPOINT_FILE))
        return True
    except BaseException:
        print('| WARNING: could not write checkpoint to %s.' % checkpoint_folder)
        return False


# function that adjusts the learning rate:
def adjust_learning_rate(base_lr, epoch, optimizer, lr_decay, lr_decay_stepsize):
    lr = base_lr * (lr_decay ** (epoch // lr_decay_stepsize))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


# adversary functions
# computes SSIM for a single block
def SSIM(x, y):
    x = x.reshape(x.size(0), -1)
    y = y.reshape(y.size(0), -1)
    N = x.size(1)
    mu_x = x.mean(1, keepdim=True)
    mu_y = y.mean(1, keepdim=True)
    sigma_x = x.std(1)
    sigma_y = y.std(1)
    sigma_xy = ((x - mu_x) * (y - mu_y)).sum(1) / (N - 1)
    mu_x_s = mu_x.squeeze(1)
    mu_y_s = mu_y.squeeze(1)
    ssim = (2 * mu_x_s * mu_y_s) * (2 * sigma_xy)
    ssim = ssim / (mu_x_s.pow(2) + mu_y_s.pow(2))
    ssim = ssim / (sigma_x.pow(2) + sigma_y.pow(2))
    return ssim


# mean SSIM using local block averaging
def MSSIM(x, y, window_size=16, stride=4):
    ssim = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
    L = x.size(2)
    W = x.size(3)
    x_inds = torch.arange(0, L - window_size + 1, stride, dtype=torch.long)
    y_inds = torch.arange(0, W - window_size + 1, stride, dtype=torch.long)
    for i in x_inds:
        for j in y_inds:
            x_sub = x[:, :, i:(i + window_size), j:(j + window_size)]
            y_sub = y[:, :, i:(i + window_size), j:(j + window_size)]
            ssim = ssim + SSIM(x_sub, y_sub)
    return ssim / x_inds.size(0) / y_inds.size(0)


# forwards input through model to get probabilities
def get_probs(model, imgs, output_prob=False):
    device = get_model_device(model)
    x = imgs.detach()
    if x.dim() == 3:
        x = x.unsqueeze(0)
    elif x.dim() > 4 and x.size(0) == 1:
        x = x.squeeze(0)
    x = x.to(device)

    with torch.no_grad():
        output = model(x)
        if output_prob:
            probs = output.detach().cpu()
        else:
            probs = F.softmax(output, dim=1).detach().cpu()

    return probs


# calls get_probs to get predictions
def get_labels(model, input, output_prob=False):
    probs = get_probs(model, input, output_prob)
    _, label = probs.max(1)
    return label.reshape(-1)
