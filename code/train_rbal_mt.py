# rbal mt
import os
import sys
import logging
from tqdm import tqdm
import argparse

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast

from models.vnet import VNet
from utils import *
from utils.loss import *
from data.transforms import RandomCrop, RandomFlip_LR, RandomFlip_UD, CenterCrop, ToTensor
from data.data_loaders import SynapseDatasest
from utils.config import Config

import random
import SimpleITK as sitk

parser = argparse.ArgumentParser()

parser.add_argument('--task', type=str, default='synapse')
parser.add_argument('--exp', type=str, default='slt_rbal_mt')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('-g', '--gpu', type=str, default='0')
parser.add_argument('-sl', '--split_labeled', type=str, default='labeled_20p')
parser.add_argument('-su', '--split_unlabeled', type=str, default='unlabeled_20p')
parser.add_argument('-se', '--split_eval', type=str, default='eval')
parser.add_argument('-m', '--mixed_precision', action='store_true', default=True)
parser.add_argument('-ep', '--max_epoch', type=int, default=300)
parser.add_argument('--batch_size', type=int, default=2)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--model_type', type=str, default="VNet")
parser.add_argument('--sup_loss', type=str, default='w_ce+dice')
parser.add_argument('--con_loss', type=str, default='wdice')
parser.add_argument('-w', '--con_w', type=float, default=1.0)
parser.add_argument('-r', '--con_rampup', type=bool, default=True)
parser.add_argument('--base_lr', type=float, default=3e-2)

args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

SEED = args.seed
random.seed(SEED)
np.random.seed(SEED)
cudnn.benchmark = False
cudnn.deterministic = True
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

config = Config(args.task)


def linear_rampup(current, rampup_length):
    """Linear rampup"""
    if current <= 0:
        return 0.0
    else:
        return current / rampup_length


def sigmoid_rampup(current, rampup_length):
    '''Exponential rampup from https://arxiv.org/abs/1610.02242'''
    if current <= 0:
        return 0.0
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


def get_current_consistency_weight(epoch, max_epoch):
    if args.con_rampup:
        # Consistency ramp-up from https://arxiv.org/abs/1610.02242
        return args.con_w * sigmoid_rampup(epoch, max_epoch)
    else:
        return args.con_w


def make_loader(split, dst_cls=SynapseDatasest, repeat=None, is_training=True, unlabeled=False):
    if is_training:
        dst = dst_cls(
            task=args.task,
            split=split,
            repeat=repeat,
            unlabeled=unlabeled,
            num_cls=config.num_cls,
            transform=
            transforms.Compose([
                RandomCrop(config.patch_size),
                RandomFlip_LR(),
                RandomFlip_UD(),
                ToTensor()
            ]),
        )
        return DataLoader(
            dst,
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=True,
            worker_init_fn=seed_worker
        )
    else:
        dst = dst_cls(
            task=args.task,
            split=split,
            is_val=True,
            num_cls=config.num_cls,
            transform=
            transforms.Compose([
                ToTensor()
            ])
        )
        return DataLoader(
            dst,
            pin_memory=True,
        )


def make_model_all(ema=False):
    if args.model_type == "VNet":
        model = VNet(
            n_channels=config.num_channels,
            n_classes=config.num_cls,
            n_filters=config.n_filters,
            normalization='batchnorm',
            has_dropout=False,
        ).cuda()
    else:
        raise NotImplementedError("model type not implemented")

    optimizer = optim.SGD(
        model.parameters(),
        lr=args.base_lr,
        momentum=0.9,
        weight_decay=3e-5,
        nesterov=True
    )
    if ema:
        for param in model.parameters():
            param.detach_()
    return model, optimizer


def make_loss_function(name, weight=None):
    if name == 'wce':
        return WeightedCrossEntropyLoss(weight=weight)
    elif name == 'wdice':
        return SoftDiceLoss(weight=weight, apply_nonlin=softmax_helper)
    elif name == 'w_ce+dice':
        return DC_and_CE_loss(weidc=weight, weice=weight)
    else:
        raise ValueError(name)


class RBALW:
    def __init__(self, num_cls, num_channel, ixist, ixied, momentum=0.99, calrange='all'):
        self.num_cls = num_cls
        self.mom = momentum

        self.clslog_list = torch.zeros((num_cls, num_cls)).cuda().detach()
        self.clsfea_list = torch.zeros((num_cls, num_channel)).cuda().detach()
        self.clsfeadis_list = (torch.ones(num_cls).cuda().detach() * 2).log()

        self.ix_st, self.ix_ed = ixist, ixied
        self.ix = ixist

        self.wei = torch.ones(num_cls).cuda().detach()

        self.calrange = calrange

    def com_jsdis(self, fea, proto, maskcls):
        fea_probs = fea.softmax(dim=1)
        proto_probs = proto.softmax(dim=0)
        proto_probs = proto_probs[None, :, None, None, None]
        fp_probs = (fea_probs + proto_probs) / 2

        fea_log = fea_probs.add(1e-10).log()
        proto_log = proto_probs.add(1e-10).log()
        fp_log = fp_probs.add(1e-10).log()

        kl_dis1 = (fea_probs * (fea_log - fp_log)).sum(1, True)
        kl_dis2 = (proto_probs * (proto_log - fp_log)).sum(1, True)

        js_dis = 1 / 2 * (kl_dis1 + kl_dis2)

        avg_js = (js_dis * maskcls).sum() / maskcls.sum()

        return avg_js

    def _biasdiv(self, input, bias='median'):
        if bias == 'median':
            return input.add(1e-10) / input.median().add(1e-10)
        elif bias == 'mean':
            return input.add(1e-10) / input.mean().add(1e-10)
        elif bias == 'min':
            return input.add(1e-10) / input.min().add(1e-10)
        elif bias == 'max':
            return input.add(1e-10) / input.max().add(1e-10)

    def _norm_scalarmm(self, input):
        return (input - input.min() + 1e-10) / (input.max() - input.min() + 1e-10)

    def _cal_weights(self, logits, fea, label, epoch_num):
        logits_de = logits.clone().detach()
        fea_de = fea.clone().detach()

        for cls in range(self.num_cls):
            cls_id = (label == cls)
            if cls_id.sum() != 0:
                # cls logit prototype ^^^^^^
                clslog = (logits_de * cls_id).sum((0, 2, 3, 4)) / cls_id.sum((0, 2, 3, 4))
                self.clslog_list[cls] = EMA(clslog, self.clslog_list[cls], self.mom).detach()

                # cls fea prototype ^^^^^^^^
                clsfea = (fea_de * cls_id).sum((0, 2, 3, 4)) / cls_id.sum((0, 2, 3, 4))
                self.clsfea_list[cls] = EMA(clsfea, self.clsfea_list[cls], self.mom).detach()

                # cls fea dis
                clsfeadis = self.com_jsdis(fea_de, self.clsfea_list[cls], cls_id)
                self.clsfeadis_list[cls] = EMA(clsfeadis, self.clsfeadis_list[cls], self.mom).detach()

        clslogsm_list = self.clslog_list.softmax(1)
        clslogun_list = (-clslogsm_list * clslogsm_list.add(1e-10).log()).sum(1).detach()

        weight = torch.zeros(self.num_cls).cuda().detach_()
        bias = torch.zeros(self.num_cls).cuda().detach_()
        if self.calrange == 'fore':
            weirefore = self._biasdiv(clslogun_list[1:], 'median')
            weight[1:] = self._norm_scalarmm(weirefore)

            biasrefore = self._biasdiv(self.clsfeadis_list[1:], 'median')
            bias[1:] = self._norm_scalarmm(biasrefore)
        else:
            weire = self._biasdiv(clslogun_list, 'median')
            weight = self._norm_scalarmm(weire)

            biasre = self._biasdiv(self.clsfeadis_list, 'median')
            bias = self._norm_scalarmm(biasre)

        self.ix = self.ix_ed + (self.ix_st - self.ix_ed) * cosine_rampdown(epoch_num, args.max_epoch)
        return (weight * bias) ** self.ix

    def init_wei(self, logits, fea, label, epoch_num):
        self.wei = self._cal_weights(logits, fea, label, epoch_num)

        return self.wei.data

    def ema_wei(self, logits, fea, label, epoch_num):
        cur_weight = self._cal_weights(logits, fea, label, epoch_num)

        self.wei = EMA(cur_weight, self.wei, self.mom)
        return self.wei.data


if __name__ == '__main__':
    import shutil

    # make logger file
    snapshot_path = f'./logs/{args.exp}/'
    maybe_mkdir(snapshot_path)
    maybe_mkdir(os.path.join(snapshot_path, 'ckpts'))

    shutil.copy("./code/train_rbal_mt.py",
                os.path.join(snapshot_path, "train_rbal_mt.py"))
    shutil.copy("./code/utils/loss.py", os.path.join(snapshot_path, "loss.py"))

    # make logger
    writer = SummaryWriter(os.path.join(snapshot_path, 'tensorboard'))
    logging.basicConfig(
        filename=os.path.join(snapshot_path, 'train.log'),
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S'
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    # make data loader
    print(args.split_unlabeled)
    print(args.split_labeled)
    unlabeled_loader = make_loader(args.split_unlabeled, unlabeled=True)
    labeled_loader = make_loader(args.split_labeled, repeat=len(unlabeled_loader.dataset))
    eval_loader = make_loader(args.split_eval, is_training=False)

    logging.info(f'{len(labeled_loader)} itertations per epoch (labeled)')
    logging.info(f'{len(unlabeled_loader)} itertations per epoch (unlabeled)')

    # make model, optimizer, and lr scheduler
    model, optimizer = make_model_all()
    ema_model, _ = make_model_all(ema=True)

    weiun = RBALW(config.num_cls, config.n_filters, 0.5, 0.1, momentum=0.99, )
    weiun_dice = RBALW(config.num_cls, config.n_filters, 0.5, 0.1, momentum=0.99, calrange='fore')

    #
    supfun = make_loss_function(args.sup_loss, np.ones(config.num_cls))
    confun = make_loss_function(args.con_loss, np.ones(config.num_cls))
    #
    cutfun = make_loss_function(args.con_loss, np.ones(config.num_cls))
    mixfun = make_loss_function(args.con_loss, np.ones(config.num_cls))

    if args.mixed_precision:
        amp_grad_scaler = GradScaler()

    warmup_epoch = 0
    weitri = False
    best_eval = 0.0
    best_epoch = 0

    for epoch_num in range(args.max_epoch + 1):
        con_w = get_current_consistency_weight(epoch_num, args.max_epoch)

        loss_list = []
        loss_sup_list = []
        loss_con_list = []

        model.train()
        for iter, (batch_l, batch_u) in enumerate(tqdm(zip(labeled_loader, unlabeled_loader))):
            optimizer.zero_grad()

            image_l, label_l = fetch_data(batch_l)
            image_u = fetch_data(batch_u, False)

            if args.mixed_precision:
                with autocast():
                    image = torch.cat([image_l, image_u], 0)
                    B, _, H, W, D = image.shape
                    tmp_bs = B // 2

                    with torch.no_grad():
                        opema, feaema = \
                            ema_model(torch.cat([image_l, image_u], 0), featri=True)

                        op_conf, op_max = opema.softmax(1).max(1, True)
                        conf = op_conf.detach().float()
                        psel = op_max.detach().long()

                        opema_sm = opema.softmax(1).add(1e-10)
                        un_ema = -opema_sm * opema_sm.log()
                        ent = un_ema.sum(1, True) / torch.tensor(config.num_cls).log()

                        # RBALW: loss weighting ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                        if epoch_num >= warmup_epoch:
                            if not weitri:
                                weitri = True
                                weimask = torch.ones(psel[tmp_bs:].size()).cuda()
                                weiun.init_wei(opema[tmp_bs:],
                                               feaema[tmp_bs:],
                                               psel[tmp_bs:].clone(),
                                               epoch_num)
                                weiun_dice.init_wei(opema[tmp_bs:],
                                                    feaema[tmp_bs:],
                                                    psel[tmp_bs:].clone(),
                                                    epoch_num)

                            else:
                                weimask = torch.ones(psel[tmp_bs:].size()).cuda()
                                weiun.ema_wei(opema[tmp_bs:],
                                              feaema[tmp_bs:],
                                              psel[tmp_bs:].clone(),
                                              epoch_num)
                                weiun_dice.ema_wei(opema[tmp_bs:],
                                                   feaema[tmp_bs:],
                                                   psel[tmp_bs:].clone(),
                                                   epoch_num)

                            supfun.update_weight(weiun_dice.wei, weiun.wei)
                            confun.update_weight(weiun_dice.wei)

                        image_lnoi = contrast_adj(image_l, 0.5)
                        image_unoi = contrast_adj(image_u, 0.5)

                        # RBADA: cuting & mixing  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                        maxvsl_list, minvsl_list, maxvsu_list, minvsu_list = [], [], [], []
                        win_size = (H // 2, W // 2, D // 2)
                        win_stride = (H // 4, W // 4, D // 4)

                        entas_l, entas_u = ent[:tmp_bs], ent[tmp_bs:]
                        imagecut_noi, labelcut = [], []
                        mixmask = torch.zeros(tmp_bs, 1, H, W, D).cuda()
                        # exit(0)
                        for b in range(tmp_bs):
                            (maxvsl, minvsl) = get_rws_unique_window(entas_l[b][0],
                                                                     win_size,
                                                                     win_stride, True, 0.0)
                            maxvsl_list.append(maxvsl)
                            minvsl_list.append(minvsl)
                            data_cut_noi = get_obcut(image_lnoi[b:b + 1], maxvsl, minvsl)
                            imagecut_noi.append(data_cut_noi)
                            label_cut = get_obcut(label_l[b:b + 1], maxvsl, minvsl)
                            labelcut.append(label_cut)
                            mixmask[b, :, minvsl[0]:maxvsl[0],
                            minvsl[1]:maxvsl[1],
                            minvsl[2]:maxvsl[2]] = 1.0

                        imagecut_noi = torch.cat(imagecut_noi, 0)
                        labelcut = torch.cat(labelcut, 0)

                        imagemix_noi = image_lnoi * (1 - mixmask)
                        pselmix = label_l * (1 - mixmask)
                        for b in range(tmp_bs):
                            (maxvsu, minvsu) = get_rws_unique_window(entas_u[b][0],
                                                                     win_size,
                                                                     win_stride, True, 0.0)
                            maxvsu_list.append(maxvsu)
                            minvsu_list.append(minvsu)
                            get_mix(imagemix_noi[b], image_unoi[b],
                                    minvsl_list[b], maxvsl_list[b], minvsu, maxvsu)
                            get_mix(pselmix[b], psel[tmp_bs:][b],
                                    minvsl_list[b], maxvsl_list[b], minvsu, maxvsu)

                    model.train()
                    op, opfea = model(torch.cat([image_lnoi, image_unoi], 0), featri=True)
                    # cut
                    opcut, _ = model(imagecut_noi, featri=True)
                    # mix
                    opmix, _ = model(imagemix_noi, featri=True)

                    # sup (ce + dice)
                    loss_sup = 0.0
                    loss_sup += 1.0 * supfun(op[:tmp_bs], label_l)

                    loss_sup += 1.0 * cutfun(opcut, labelcut)
                    loss_sup += 1.0 * mixfun(opmix, pselmix, (1 - mixmask).float())

                    # cps (ce + dice)
                    loss_con = 0.0
                    loss_con += 1.0 * confun(op[tmp_bs:], psel[tmp_bs:])

                    loss_con += 1.0 * mixfun(opmix, pselmix, mixmask.float())

                    # loss total
                    loss = loss_sup + con_w * loss_con

                amp_grad_scaler.scale(loss).backward()
                amp_grad_scaler.step(optimizer)
                amp_grad_scaler.update()

                alpha = min(1 - 1 / (epoch_num + 1), 0.99)
                for ema_param, param in zip(ema_model.parameters(), model.parameters()):
                    ema_param.data.mul_(alpha).add_(1 - alpha, param.data)
            else:
                raise NotImplementedError

            loss_list.append(loss.item())
            loss_sup_list.append(loss_sup.item())
            loss_con_list.append(loss_con.item())

        writer.add_scalar('loss/loss', np.mean(loss_list), epoch_num)
        writer.add_scalar('loss/sup', np.mean(loss_sup_list), epoch_num)
        writer.add_scalar('loss/con', np.mean(loss_con_list), epoch_num)

        logging.info(f'epoch {epoch_num} : '
                     f'losssup: {np.mean(loss_sup_list)}, '
                     f'losscon:{np.mean(loss_con_list)} '
                     )

        optimizer.param_groups[0]['lr'] = poly_lr(epoch_num, args.max_epoch, args.base_lr, 0.9)

        if epoch_num % 10 == 0:
            model.eval()
            with torch.no_grad():
                (dice_mean, dice_std, _) = \
                    validation_all_case_fast([model], eval_loader, config.num_cls, patch_size=(64, 128, 128))

            writer.add_scalar('val_dice', np.mean(dice_mean), epoch_num)
            logging.info(f'eval epoch {epoch_num}, dice: {np.mean(dice_mean)}, {dice_mean}')

            if np.mean(dice_mean) > best_eval:
                best_eval = np.mean(dice_mean)
                best_epoch = epoch_num
                save_path = os.path.join(snapshot_path, f'ckpts/best_model.pth')
                torch.save(model.state_dict(), save_path)

                logging.info(f'saving best model to {save_path}')
                logging.info(f'\t best eval dice is {best_eval} in epoch {best_epoch}')

    writer.close()
