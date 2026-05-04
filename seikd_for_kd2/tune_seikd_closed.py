#!/usr/bin/env python
# ============================================================
# tune_seikd_closed.py - SeIKD + FitNet 闭集蒸馏调参 (Optuna)
#
# 放置位置: KD_2/tune_seikd_closed.py
#
# 复现 SeIKD baseline 用. 论文未给出 alpha (SeIKD KL 损失权重) 和
# beta_feat (FitNet 损失权重), 用 Optuna 搜这两个参数, 其它一律按
# 合理默认值固定:
#     gamma=1.0, kd_T=4, sinkhorn_eps=4, sinkhorn_iters=5,
#     hint_layer=4, init_epochs=30
#
# 搜索空间 (round 1, 全局范围, log-uniform):
#     alpha     ∈ [0.1, 50.0]
#     beta_feat ∈ [1.0, 500.0]
# 跑完 round 1 后可在 SUBSET_SEARCH_RANGES 里填子集独立的窄范围,
# 用新 study_name 跑 round 2 复跑.
#
# 使用方法:
#   # 单子集调参
#   python tune_seikd_closed.py \
#       --path_t ./save/models/<teacher>/<teacher>_best.pth \
#       --subset_id 0 --epochs 30 --n_trials 30 \
#       --study_name seikd_sub0_round1
#
#   # 全局调参 (5 子集平均)
#   python tune_seikd_closed.py \
#       --path_t ./save/models/<teacher>/<teacher>_best.pth \
#       --epochs 30 --n_trials 30 \
#       --study_name seikd_global_round1
# ============================================================

from __future__ import print_function

import os
import argparse
import sys
import random

import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.backends.cudnn as cudnn

from models import model_dict
from models.util import ConvReg
from dataset.cifar100_subset import get_cifar100_closed_subset_dataloaders
from dataset.cifar100_subset import CLASSES_PER_SUBSET
from helper.util import adjust_learning_rate
from helper.loops import validate

from distiller_zoo.SeIKD_closed import DistillKL
from distiller_zoo.FitNet import HintLoss
from helper.train_seikd_closed import (
    train_distill_seikd_closed,
    pretrain_conv_reg,
)


# Round 2 之后填: 每子集独立的窄范围 (log-uniform)
# 没填的 subset_id 走全局 round 1 范围 (FALLBACK_*)
SUBSET_SEARCH_RANGES = {
    # 0: {'alpha': (..., ...), 'beta_feat': (..., ...)},
}

FALLBACK_ALPHA_RANGE = (0.1, 50.0)
FALLBACK_BETA_FEAT_RANGE = (1.0, 500.0)


def set_random_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_teacher_name(model_path):
    segments = model_path.split('/')[-2].split('_')
    if segments[0] != 'wrn':
        return segments[0]
    else:
        return segments[0] + '_' + segments[1] + '_' + segments[2]


def load_teacher(model_path, n_cls):
    model_name = get_teacher_name(model_path)
    model = model_dict[model_name](num_classes=n_cls)
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model'])
    return model


def train_one_subset(subset_id, opt):
    """跑一个子集, 返回 best test acc (float)"""
    print("\n" + "=" * 60)
    print("  子集 {} (类 {}~{})".format(
        subset_id, subset_id * 20, subset_id * 20 + 19))
    print("=" * 60)

    set_random_seed(opt.seed, deterministic=True)

    # ==================== 数据 ====================
    train_loader, val_loader, n_data, class_indices = \
        get_cifar100_closed_subset_dataloaders(
            subset_id=subset_id,
            batch_size=opt.batch_size,
            num_workers=opt.num_workers,
        )
    num_classes_student = CLASSES_PER_SUBSET  # 20
    num_classes_teacher = 100

    # 训练循环要用到
    opt.subset_id = subset_id
    opt.num_classes_student = num_classes_student

    # ==================== 模型 ====================
    model_t = load_teacher(opt.path_t, num_classes_teacher)
    model_s = model_dict[opt.model_s](num_classes=num_classes_student)

    # ==================== 探测中间特征维度并构建 ConvReg ====================
    data_dummy = torch.randn(2, 3, 32, 32)
    model_t.eval()
    model_s.eval()
    feat_t, _ = model_t(data_dummy, is_feat=True)
    feat_s, _ = model_s(data_dummy, is_feat=True)
    s_shape = feat_s[opt.hint_layer].shape
    t_shape = feat_t[opt.hint_layer].shape
    conv_reg = ConvReg(s_shape, t_shape)

    # ==================== 组装 ====================
    module_list = nn.ModuleList([model_s, conv_reg, model_t])
    trainable_list = nn.ModuleList([model_s, conv_reg])

    criterion_cls = nn.CrossEntropyLoss()
    criterion_div = DistillKL(opt.kd_T)
    criterion_hint = HintLoss()
    criterion_list = nn.ModuleList([criterion_cls, criterion_div, criterion_hint])

    optimizer = optim.SGD(
        trainable_list.parameters(),
        lr=opt.learning_rate,
        momentum=opt.momentum,
        weight_decay=opt.weight_decay,
    )

    if torch.cuda.is_available():
        module_list.cuda()
        criterion_list.cuda()
        cudnn.benchmark = True

    # ==================== ConvReg 预训练 ====================
    if opt.init_epochs > 0:
        pretrain_conv_reg(
            model_s=model_s,
            model_t=model_t,
            conv_reg=conv_reg,
            train_loader=train_loader,
            opt=opt,
            logger=None,                 # 调参脚本不写 tb
            num_epochs=opt.init_epochs,
            lr=opt.learning_rate,
        )

    # ==================== 正式训练 ====================
    best_acc = 0
    for epoch in range(1, opt.epochs + 1):
        adjust_learning_rate(epoch, opt, optimizer)

        train_acc, train_loss = train_distill_seikd_closed(
            epoch, train_loader, module_list, criterion_list, optimizer, opt
        )
        test_acc, test_acc_top5, test_loss = validate(
            val_loader, model_s, criterion_cls, opt
        )

        test_acc_val = test_acc.item() if torch.is_tensor(test_acc) else test_acc
        if test_acc_val > best_acc:
            best_acc = test_acc_val

        if epoch % 10 == 0 or epoch == opt.epochs:
            print("  子集{} Epoch {}/{}: test_acc={:.2f}%, best={:.2f}%".format(
                subset_id, epoch, opt.epochs, test_acc_val, best_acc))

    print("\n  >>> 子集 {} 最终 best_acc: {:.2f}%".format(subset_id, best_acc))
    return best_acc


def parse_args():
    parser = argparse.ArgumentParser('SeIKD + FitNet 闭集蒸馏调参')

    # 基础
    parser.add_argument('--path_t', type=str, required=True)
    parser.add_argument('--model_s', type=str, default='resnet14')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--init_epochs', type=int, default=30,
                        help='ConvReg 预训练轮数 (默认 30, 与 baseline 复现一致)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--print_freq', type=int, default=200)
    parser.add_argument('--seed', type=int, default=0)

    # 单子集调参
    parser.add_argument('--subset_id', type=int, default=None, choices=[0, 1, 2, 3, 4],
                        help='指定调参的子集编号 (0-4)。不指定则跑 5 子集平均')

    # 优化器 (固定)
    parser.add_argument('--learning_rate', type=float, default=0.05)
    parser.add_argument('--lr_decay_epochs', type=str, default='150,180,210')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--momentum', type=float, default=0.9)

    # 固定项 (不参与调参)
    parser.add_argument('--gamma', type=float, default=1.0,
                        help='CE 损失权重 (固定)')
    parser.add_argument('--hint_layer', type=int, default=4,
                        help='FitNet 对齐层 (默认 4, 最深层)')
    parser.add_argument('--kd_T', type=float, default=4.0,
                        help='DistillKL 温度 (固定)')
    parser.add_argument('--sinkhorn_eps', type=float, default=4.0,
                        help='Sinkhorn 熵正则 ε (与 SeIKD 原版一致)')
    parser.add_argument('--sinkhorn_iters', type=int, default=5,
                        help='Sinkhorn 迭代次数 (与 SeIKD 原版一致)')

    # 占位 (会被 Optuna 覆盖)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta_feat', type=float, default=100.0)

    # Optuna
    parser.add_argument('--n_trials', type=int, default=30)
    parser.add_argument('--study_name', type=str, default='seikd_closed',
                        help='Optuna study 名称, 不同轮次请用不同名称')
    parser.add_argument('--db_dir', type=str, default='./optuna_db',
                        help='存放 Optuna 数据库的文件夹')

    opt = parser.parse_args()
    opt.lr_decay_epochs = [int(x) for x in opt.lr_decay_epochs.split(',')]

    if not os.path.isdir(opt.db_dir):
        os.makedirs(opt.db_dir)

    return opt


def main():
    opt = parse_args()

    try:
        import optuna
    except ImportError:
        print("请先安装 Optuna: python -m pip install optuna")
        sys.exit(1)

    # 要调参的子集列表
    if opt.subset_id is not None:
        subsets_to_tune = [opt.subset_id]
        print("\n>>> 单子集调参: 子集 {}".format(opt.subset_id))
    else:
        subsets_to_tune = list(range(5))
        print("\n>>> 全局调参: 5 子集平均")

    def objective(trial):
        # 单子集模式优先用窄范围, 没填就 fallback 全局
        if (opt.subset_id is not None
                and opt.subset_id in SUBSET_SEARCH_RANGES):
            r = SUBSET_SEARCH_RANGES[opt.subset_id]
            alpha_range = r.get('alpha', FALLBACK_ALPHA_RANGE)
            bf_range = r.get('beta_feat', FALLBACK_BETA_FEAT_RANGE)
            range_desc = "sub{} narrow".format(opt.subset_id)
        else:
            alpha_range = FALLBACK_ALPHA_RANGE
            bf_range = FALLBACK_BETA_FEAT_RANGE
            range_desc = "global full"

        opt.alpha     = trial.suggest_float('alpha',     *alpha_range, log=True)
        opt.beta_feat = trial.suggest_float('beta_feat', *bf_range,    log=True)

        print("\n>>> Trial {} ({}): alpha={:.4f}, beta_feat={:.2f}".format(
            trial.number, range_desc, opt.alpha, opt.beta_feat))

        accs = []
        for subset_id in subsets_to_tune:
            acc = train_one_subset(subset_id, opt)
            acc_val = acc.item() if torch.is_tensor(acc) else acc
            accs.append(acc_val)

            # 多子集模式下, 跑完一个子集就上报+尝试剪枝
            if len(subsets_to_tune) > 1:
                current_avg = float(np.mean(accs))
                trial.report(current_avg, subset_id)
                if trial.should_prune():
                    print("  >>> Trial {} 被剪枝 (子集{}, 当前均值={:.2f}%)".format(
                        trial.number, subset_id, current_avg))
                    raise optuna.TrialPruned()

        avg_acc = float(np.mean(accs))
        for i, sid in enumerate(subsets_to_tune):
            trial.set_user_attr('subset_{}_acc'.format(sid), accs[i])
        return avg_acc

    db_path = 'sqlite:///{}'.format(
        os.path.join(opt.db_dir, opt.study_name + '.db'))
    print(">>> 数据库路径: {}".format(db_path))

    study = optuna.create_study(
        study_name=opt.study_name,
        direction='maximize',
        storage=db_path,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=1,
        ),
    )

    study.optimize(objective, n_trials=opt.n_trials)

    print("\n" + "=" * 60)
    print("  Optuna 调参完成!")
    print("=" * 60)
    print("  最佳 trial: #{}".format(study.best_trial.number))
    print("  最佳准确率: {:.2f}%".format(study.best_value))
    print("  最佳参数:")
    for key, value in study.best_params.items():
        print("    {} = {}".format(key, value))
    print("=" * 60)

    print("\n  最佳 trial 各子集结果:")
    for sid in subsets_to_tune:
        key = 'subset_{}_acc'.format(sid)
        if key in study.best_trial.user_attrs:
            print("    子集 {}: {:.2f}%".format(
                sid, study.best_trial.user_attrs[key]))


if __name__ == '__main__':
    main()
