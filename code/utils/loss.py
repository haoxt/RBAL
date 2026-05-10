import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from utils import *

import random

import SimpleITK as sitk
from skimage import measure

softmax_helper = lambda x: F.softmax(x, 1)

insigmoid_helper = lambda x: F.sigmoid(-1500 * x)

custom_helper = lambda x, k: 2 * ((k * x).exp() - 1) / (k.exp() - 1) - 1


def sum_tensor(inp, axes, keepdim=False):
    axes = np.unique(axes).astype(int)
    if keepdim:
        for ax in axes:
            inp = inp.sum(int(ax), keepdim=True)
    else:
        for ax in sorted(axes, reverse=True):
            inp = inp.sum(int(ax))
    return inp


def get_tp_fp_fn_tn(net_output, gt, axes=None, binmask=None):
    """
    net_output must be (b, c, x, y(, z)))
    gt must be a label map (shape (b, 1, x, y(, z)) OR shape (b, x, y(, z))) or one hot encoding (b, c, x, y(, z))
    if mask is provided it must have shape (b, 1, x, y(, z)))
    :param net_output:
    :param gt:
    :param axes: can be (, ) = no summation
    :param binmask:
    :return:
    """
    if axes is None:
        axes = tuple(range(2, len(net_output.size())))

    shp_x = net_output.shape
    shp_y = gt.shape

    with torch.no_grad():
        if len(shp_x) != len(shp_y):
            gt = gt.view((shp_y[0], 1, *shp_y[1:]))

        # already one hot
        if all([i == j for i, j in zip(net_output.shape, gt.shape)]):
            y_onehot = gt
        # to one hot
        else:
            gt = gt.long()
            y_onehot = torch.zeros(shp_x)
            if net_output.device.type == "cuda":
                y_onehot = y_onehot.cuda(net_output.device.index)
            y_onehot.scatter_(1, gt, 1)

    tp = net_output * y_onehot
    fp = net_output * (1 - y_onehot)
    fn = (1 - net_output) * y_onehot
    tn = (1 - net_output) * (1 - y_onehot)

    if binmask is not None:
        tp = tp * binmask
        fp = fp * binmask
        fn = fn * binmask
        tn = tn * binmask

    if len(axes) > 0:
        tp = sum_tensor(tp, axes, keepdim=False)
        fp = sum_tensor(fp, axes, keepdim=False)
        fn = sum_tensor(fn, axes, keepdim=False)
        tn = sum_tensor(tn, axes, keepdim=False)

    return tp, fp, fn, tn


class SoftDiceLoss(nn.Module):
    def __init__(self, weight=None, apply_nonlin=None, smooth=1e-10):
        """
        """
        super(SoftDiceLoss, self).__init__()
        if weight is not None:
            self.weight = torch.FloatTensor(weight).cuda().detach()
        else:
            self.weight = None

        self.apply_nonlin = apply_nonlin
        self.smooth = smooth

    def forward(self, x, y, binmask=None, is_training=True):
        shp_x = x.shape

        axes = [0] + list(range(2, len(shp_x)))

        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        tp, fp, fn, _ = get_tp_fp_fn_tn(x, y, axes, binmask=binmask)

        nominator = 2 * tp
        denominator = 2 * tp + fp + fn

        dc = (nominator) / (denominator + self.smooth)

        if not is_training:
            return dc
        else:
            if self.weight is not None:
                dc[1:] *= self.weight[1:]
                return 1 - dc[1:].sum() / (self.weight[1:].sum() + 1e-10)
            else:
                return 1 - dc[1:].mean()

    def update_weight(self, weight):
        self.weight = weight


class WeightedCrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(self, weight=None):
        if weight is not None:
            weight = torch.FloatTensor(weight).cuda()
        else:
            weight = None

        super().__init__(weight=weight, reduction='none')

    def forward(self, input, target):
        '''
        - input: B, C, [WHD]
        - target: B, [WHD] / B, 1, [WHD]
        '''

        if len(target.shape) == len(input.shape):
            assert target.shape[1] == 1
            target = target[:, 0]

        loss = super().forward(input, target.long())

        if self.weight is not None:
            return torch.sum(loss) / \
                   (torch.sum(self.weight[target.long().view(-1)]) + 1e-10)
        else:
            return torch.mean(loss)

    def update_weight(self, weight):
        self.weight = weight


class DC_and_CE_loss(nn.Module):
    def __init__(self, weidc=None, weice=None, aggregate="sum"):
        super().__init__()

        self.lwdc = 0.5
        self.lwce = 0.5
        self.aggregate = aggregate

        self.dc = SoftDiceLoss(weight=weidc, apply_nonlin=softmax_helper)
        self.ce = WeightedCrossEntropyLoss(weight=weice)

    def forward(self, net_output, target):
        """
        target must be b, c, x, y(, z) with c=1
        :param net_output:
        :param target:
        :return:
        """
        dc_loss = self.dc(net_output, target) \
            if self.lwdc != 0 else 0

        ce_loss = self.ce.forward(net_output, target[:, 0].long()) \
            if self.lwce != 0 else 0

        if self.aggregate == "sum":
            result = self.lwdc * dc_loss + self.lwce * ce_loss
        else:
            raise NotImplementedError("nah son")
        return result

    def update_weight(self, weidc, weice):
        self.dc.weight = weidc
        self.ce.weight = weice


# ----------------------------------------------------------------------------------------------------------------------


def get_bboxes(gt, C, rec=False):
    B, _, H, W, D = gt.size()
    gt_onehot = torch.zeros(B, C, H, W, D).cuda()
    gt_onehot = gt_onehot.scatter_(1, gt, 1.0)

    bounding_boxes = -torch.ones((B, C, 2, 3)).cuda()
    for b in range(B):
        for c in range(1, C):  #
            mask = gt_onehot[b, c]
            if mask.sum() == 0:
                continue

            if rec:
                mask = mask.cpu().numpy()
                components = measure.label(mask, connectivity=3)
                largest_component = (components == (np.argmax(np.bincount(components.flat)[1:]) + 1))
                mask = torch.tensor(largest_component).cuda().int()

            nonzero_indices = torch.nonzero(mask)  # (N, 3)
            maxvalues, minvalues = nonzero_indices.max(dim=0).values, \
                                   nonzero_indices.min(dim=0).values
            xc, yc, zc = (maxvalues + minvalues) // 2
            xr, yr, zr = (maxvalues - minvalues) // 2 + 1
            bounding_boxes[b, c] = torch.tensor([[xc, yc, zc],
                                                 [xr, yr, zr]])

    return bounding_boxes.int()


def get_padded(data, cur_size, max_size):
    assert len(cur_size) == 3

    tar_ratio = (cur_size / max_size).max()
    tar_size = (max_size * tar_ratio).int()
    pad_size = tar_size - cur_size

    data = F.pad(data, (pad_size[2] // 2, pad_size[2] - pad_size[2] // 2,
                        pad_size[1] // 2, pad_size[1] - pad_size[1] // 2,
                        pad_size[0] // 2, pad_size[0] - pad_size[0] // 2))
    return data


def get_obcut(data, maxvs, minvs):
    cut_data = data[..., minvs[0]:maxvs[0],
               minvs[1]:maxvs[1],
               minvs[2]:maxvs[2]].contiguous()
    return cut_data


def get_mix(input1, input2, index1min, index1max, index2min, index2max):
    input1[..., index1min[0]: index1max[0],
    index1min[1]: index1max[1],
    index1min[2]: index1max[2]] = \
        input2[..., index2min[0]: index2max[0],
        index2min[1]: index2max[1],
        index2min[2]: index2max[2]]


def get_window_3d(data, window_size, stride):
    H, W, D = data.shape
    H_window, W_window, D_window = window_size
    H_stride, W_stride, D_stride = stride

    num_H = (H - H_window) // H_stride + 1
    num_W = (W - W_window) // W_stride + 1
    num_D = (D - D_window) // D_stride + 1

    windows, windows_value = [], []
    sel_window, sel_value = None, 0.0

    for i in range(num_H):
        for j in range(num_W):
            for k in range(num_D):
                ilow, ihigh = i * H_stride, i * H_stride + H_window
                jlow, jhigh = j * W_stride, j * W_stride + W_window
                klow, khigh = k * D_stride, k * D_stride + D_window

                window_value = data[ilow: ihigh, jlow: jhigh, klow: khigh]
                windows.append(([ihigh, jhigh, khigh], [ilow, jlow, klow]))
                windows_value.append(window_value.mean())
                if i == 0 and j == 0 and k == 0:
                    sel_window = ([ihigh, jhigh, khigh], [ilow, jlow, klow])
                    sel_value = window_value.mean()
                if window_value.mean() >= sel_value:
                    sel_window = ([ihigh, jhigh, khigh], [ilow, jlow, klow])
                    sel_value = window_value.mean()

    return sel_window, windows, torch.stack(windows_value, 0)


# roulette wheel selection unique
def rws_unique(weights, selnum, weights_mask=None):
    assert selnum <= len(weights)

    sel_indices = []

    if weights_mask is not None:
        assert len(weights) == len(weights_mask)
        assert selnum <= weights_mask.sum().item()
        candidate_weights = weights[weights_mask]
        candidate_indices = torch.nonzero(weights_mask, as_tuple=True)[0]
        remaining_weights = candidate_weights.clone()
        remaining_indices = candidate_indices.clone()
    else:
        remaining_weights = weights.clone()
        remaining_indices = torch.arange(len(weights))

    for _ in range(selnum):
        prob = remaining_weights / remaining_weights.sum()
        cum_prob = torch.cumsum(prob, dim=0)

        ran_value = torch.rand(1).item()

        sel_index = torch.searchsorted(cum_prob, ran_value).item()
        sel_indices.append(remaining_indices[sel_index].item())

        remaining_weights = torch.cat([remaining_weights[:sel_index], remaining_weights[sel_index + 1:]])
        remaining_indices = torch.cat([remaining_indices[:sel_index], remaining_indices[sel_index + 1:]])

    return torch.tensor(sel_indices)


def get_rws_unique_window(un, slsize, slstride, sel=True, sel_range=0.8):
    (maxvs_h2_l, minvs_h2_l), windows, windows_val = get_window_3d(un, slsize, slstride)
    if sel:
        sel_index = rws_unique(windows_val, 1, windows_val >= torch.quantile(windows_val, sel_range))
        (maxvs_h2_l, minvs_h2_l) = windows[sel_index]
    return maxvs_h2_l, minvs_h2_l


def contrast_adj(image, crdelta):
    image_noi = image.clone()

    cr = np.random.uniform(1 - crdelta, 1 + crdelta)
    image_noi = cr * (image_noi - image_noi.mean()) + image_noi.mean()

    image_noi = image_noi.clamp(0, 1)
    return image_noi


def get_onehot(label, ohsize):
    one_hot = torch.zeros(ohsize).float().to(label.device)
    one_hot.scatter_(1, label.long(), 1)

    return one_hot


def linear_rampup(current, rampup_length):
    """Linear rampup"""
    assert current >= 0 and rampup_length >= 0
    if current >= rampup_length:
        return 1.0
    else:
        return current / rampup_length


def sigmoid_rampup(current, rampup_length):
    '''Exponential rampup from https://arxiv.org/abs/1610.02242'''
    if rampup_length == 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampup_length)
        phase = 1.0 - current / rampup_length
        return float(np.exp(-5.0 * phase * phase))


def cosine_rampdown(current, rampdown_length):
    """Cosine rampdown from https://arxiv.org/abs/1608.03983"""
    if current <= 0:
        return 1.0
    else:
        current = np.clip(current, 0.0, rampdown_length)
        return float(0.5 * (np.cos(np.pi * current / rampdown_length) + 1))
