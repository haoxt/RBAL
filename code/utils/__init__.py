import os
import math
from tqdm import tqdm
import numpy as np
import random
import SimpleITK as sitk

import torch
import torch.nn.functional as F
import torch.nn as nn
import sys
from utils.config import Config


def EMA(cur_weight, past_weight, momentum=0.9):
    new_weight = momentum * past_weight + (1 - momentum) * cur_weight
    return new_weight


def kaiming_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            torch.nn.init.kaiming_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm3d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model


def xavier_normal_init_weight(model):
    for m in model.modules():
        if isinstance(m, nn.Conv3d):
            torch.nn.init.xavier_normal_(m.weight)
        elif isinstance(m, nn.BatchNorm3d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
    return model


def print_func(item):
    if type(item) == torch.Tensor:
        return [round(x, 4) for x in item.data.cpu().numpy().tolist()]
    elif type(item) == np.ndarray:
        return [round(x, 4) for x in item.tolist()]
    else:
        raise TypeError


def softmax(x):
    x_exp = np.exp(x)
    x_sum = np.sum(x_exp, axis=0, keepdims=True)
    s = x_exp / (x_sum)
    return s


def poly_lr(epoch, max_epochs, initial_lr, exponent=0.9):
    return initial_lr * (1 - epoch / max_epochs) ** exponent


def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


def maybe_mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def read_nifti(path):
    itk_img = sitk.ReadImage(path)
    itk_arr = sitk.GetArrayFromImage(itk_img)
    return itk_arr


def read_list(split, task="synapse"):
    config = Config(task)
    ids_list = np.loadtxt(
        os.path.join(config.save_dir, 'splits', f'{split}.txt'),
        dtype=str
    ).tolist()
    return sorted(ids_list)


def read_data(data_id, task, nifti=False, test=False, normalize=False):
    config = Config(task)

    im_path = os.path.join(config.save_dir, 'npy', f'{data_id}_image.npy')
    lb_path = os.path.join(config.save_dir, 'npy', f'{data_id}_label.npy')

    if not os.path.exists(im_path) or not os.path.exists(lb_path):
        raise ValueError(data_id)
    image = np.load(im_path)
    label = np.load(lb_path)

    if normalize:
        image = image.clip(min=-75, max=275)
        image = (image - image.min()) / (image.max() - image.min())
        image = image.astype(np.float32)

    return image, label


def fetch_data(batch, labeled=True):
    image = batch['image'].cuda()
    if labeled:
        label = batch['label'].cuda()
        if len(label.size()) == 4:
            label = label.unsqueeze(1)

        return image, label
    else:
        return image


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ----------------------------------------------------------------------------------------------------------------------
def test_all_case(net, ids_list, task, num_classes, patch_size, stride_xy, stride_z, test_save_path=None):
    for data_id in tqdm(ids_list):
        image, _ = read_data(data_id, task, test=True, normalize=True)
        pred, _ = test_single_case(
            net,
            image,
            stride_xy,
            stride_z,
            patch_size,
            num_classes=num_classes
        )
        out = sitk.GetImageFromArray(pred.astype(np.float32))
        sitk.WriteImage(out, f'{test_save_path}/{data_id}.nii.gz')


def test_single_case(net, image, stride_xy, stride_z, patch_size, num_classes):
    image = image[np.newaxis]
    _, dd, ww, hh = image.shape

    sz = math.ceil((dd - patch_size[0]) / stride_z) + 1
    sx = math.ceil((ww - patch_size[1]) / stride_xy) + 1
    sy = math.ceil((hh - patch_size[2]) / stride_xy) + 1
    score_map = np.zeros((num_classes,) + image.shape[1:4]).astype(np.float32)
    cnt = np.zeros(image.shape[1:4]).astype(np.float32)
    for z in range(sz):
        zs = min(stride_z * z, dd - patch_size[0])
        for x in range(sx):
            xs = min(stride_xy * x, ww - patch_size[1])
            for y in range(sy):
                ys = min(stride_xy * y, hh - patch_size[2])

                test_patch = image[:, zs:zs + patch_size[0], xs:xs + patch_size[1], ys:ys + patch_size[2]]
                test_patch = np.expand_dims(test_patch, axis=0).astype(np.float32)
                test_patch = torch.from_numpy(test_patch).cuda()
                y = net(test_patch)  # <--
                y = F.softmax(y, dim=1)  # <--
                y = y.cpu().data.numpy()
                y = y[0, ...]
                score_map[:, zs:zs + patch_size[0], xs:xs + patch_size[1], ys:ys + patch_size[2]] += y
                cnt[zs:zs + patch_size[0], xs:xs + patch_size[1], ys:ys + patch_size[2]] += 1

    score_map = score_map / np.expand_dims(cnt, axis=0)
    label_map = np.argmax(score_map, axis=0)

    return label_map, score_map


# ----------------------------------------------------------------------------------------------------------------------
def validation_all_case_fast(model_list, loader, num_classes, patch_size=(80, 160, 160), stride_xy=32, stride_z=16):
    from medpy import metric

    def cal_metric_dice(pred, gt):
        if pred.sum() > 0 and gt.sum() > 0:
            dice = metric.binary.dc(pred, gt)
            return np.array([dice])
        else:
            return np.zeros(1)

    total_metric = []
    for batch in loader:
        image, gt = fetch_data(batch)
        print(f"evaling ...")
        gt = gt.cpu().numpy()
        (phard, psoft) = validation_single_case_fast(model_list,
                                                     image.squeeze(),
                                                     stride_xy, stride_z, patch_size,
                                                     num_classes=num_classes)

        case_metric = np.zeros((1, num_classes - 1))
        for i in range(1, num_classes):
            case_metric[:, i - 1] = cal_metric_dice(phard == i, gt == i)
        total_metric.append(np.expand_dims(case_metric, axis=0))

    all_metric = np.concatenate(total_metric, axis=0)
    avg_dice, std_dice = np.mean(all_metric, axis=0)[0], np.std(all_metric, axis=0)[0]

    return (avg_dice, std_dice, all_metric)


def validation_single_case_fast(model_list, image, stride_xy, stride_z, patch_size, num_classes=1):
    image = image.cpu().numpy()
    d, h, w = image.shape  # <-- take care the shape
    patch_size = (patch_size[2], patch_size[1], patch_size[0])  # <-- take care the shape

    # if the size of image is less than patch_size, then padding it
    add_pad = False
    if d < patch_size[2]:
        d_pad = patch_size[2] - d
        add_pad = True
    else:
        d_pad = 0
    if h < patch_size[1]:
        h_pad = patch_size[1] - h
        add_pad = True
    else:
        h_pad = 0
    if w < patch_size[0]:
        w_pad = patch_size[0] - w
        add_pad = True
    else:
        w_pad = 0

    dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2
    hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
    wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
    if add_pad:
        image = np.pad(image, [(dl_pad, dr_pad), (hl_pad, hr_pad), (wl_pad, wr_pad)],
                       mode='constant', constant_values=0)
    dd, hh, ww = image.shape

    sz = math.ceil((dd - patch_size[2]) / stride_z) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_xy) + 1
    sx = math.ceil((ww - patch_size[0]) / stride_xy) + 1
    # score_map : CxDxHxW, cnt: DxHxW
    score_map = np.zeros((num_classes,) + image.shape).astype(np.float32)
    cnt = np.zeros(image.shape).astype(np.float32)

    bs = 0
    total_bs = 0
    image = torch.from_numpy(image.astype(np.float32)).cuda()
    for z in range(0, sz):
        zs = min(stride_z * z, dd - patch_size[2])
        for y in range(0, sy):
            ys = min(stride_xy * y, hh - patch_size[1])
            for x in range(0, sx):
                xs = min(stride_xy * x, ww - patch_size[0])

                test_patch = image[zs:zs + patch_size[2], ys:ys + patch_size[1], xs:xs + patch_size[0]]
                test_patch = test_patch.unsqueeze(0).unsqueeze(0)

                if bs == 0:
                    test_patches = test_patch
                    test_patches_info = {str(bs): (zs, ys, xs)}
                else:
                    test_patches = torch.cat((test_patches, test_patch), dim=0)
                    test_patches_info[str(bs)] = (zs, ys, xs)

                cnt[zs:zs + patch_size[2], ys:ys + patch_size[1], xs:xs + patch_size[0]] += 1

                bs += 1
                total_bs += 1
                if bs == 16 or total_bs == sz * sy * sx:
                    with torch.no_grad():
                        outs = 0.0
                        for model in model_list:
                            outputs = model(test_patches)
                            if isinstance(outputs, list):
                                outs += torch.stack(outputs, 0).mean(0)
                            else:
                                outs = outputs

                        outs = F.softmax(outs, dim=1).cpu().data.numpy()

                    for i in range(bs):
                        zs, ys, xs = test_patches_info[str(i)]

                        output_score = outs[i, :, :, :, :]
                        score_map[:, zs:zs + patch_size[2], ys:ys + patch_size[1], xs:xs + patch_size[0]] += \
                            output_score

                    bs = 0

    # score map: CxDxHxW, label_map: CxDxHxW -> DxHxW
    score_map /= np.expand_dims(cnt, axis=0)
    label_map = np.argmax(score_map, axis=0)

    if add_pad:
        score_map = score_map[:, dl_pad:dl_pad + d, hl_pad:hl_pad + h, wl_pad:wl_pad + w]
        label_map = label_map[dl_pad:dl_pad + d, hl_pad:hl_pad + h, wl_pad:wl_pad + w]

    return (label_map, score_map)
