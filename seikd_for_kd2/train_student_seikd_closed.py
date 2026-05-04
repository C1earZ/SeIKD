# ============================================================
# train_student_seikd_closed.py - 在 KD_2 调参环境下跑 SeIKD baseline
#
# 放置位置: KD_2/train_student_seikd_closed.py
#
# 与 train_student_elot_closed.py 的区别:
#   - 删除 ELOT/PCA 投影层 / FitNet ConvReg 预训练
#   - 损失改为 SeIKD 论文版: γ · CE + α · KL[sinkhorn(s), sinkhorn(t)]
#   - 教师 logits 用 class_indices 切到 K=20 维 (兼容任意子集)
#
# 使用方法:
#   python train_student_seikd_closed.py \
#       --path_t ./save/models/ResNet50_cifar100_.../ResNet50_best.pth \
#       --model_s resnet14 \
#       --subset_id 0 \
#       --gamma 1.0 --alpha 1.0 --kd_T 4
# ============================================================

from __future__ import print_function

import os
import argparse
import socket
import time
import random

import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import torch.backends.cudnn as cudnn

import tensorboard_logger as tb_logger

from models import model_dict
from dataset.cifar100_subset import get_cifar100_closed_subset_dataloaders
from dataset.cifar100_subset import CLASSES_PER_SUBSET
from helper.util import adjust_learning_rate
from helper.loops import validate

from distiller_zoo.SeIKD_closed import DistillKL
from helper.train_seikd_closed import train_distill_seikd_closed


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
    print('==> 加载教师模型...')
    model_name = get_teacher_name(model_path)
    model = model_dict[model_name](num_classes=n_cls)
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model'])
    print('==> 教师模型加载完成: {}'.format(model_name))
    return model


def parse_option():
    hostname = socket.gethostname()
    parser = argparse.ArgumentParser('SeIKD 闭集蒸馏 baseline')

    # ==================== 训练基础参数 ====================
    parser.add_argument('--print_freq', type=int, default=100)
    parser.add_argument('--save_freq', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=240)

    # ==================== 优化器参数 ====================
    parser.add_argument('--learning_rate', type=float, default=0.05)
    parser.add_argument('--lr_decay_epochs', type=str, default='150,180,210')
    parser.add_argument('--lr_decay_rate', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--momentum', type=float, default=0.9)

    # ==================== 模型与数据集 ====================
    parser.add_argument('--dataset', type=str, default='cifar100',
                        choices=['cifar100'])
    parser.add_argument('--model_s', type=str, default='resnet14',
                        choices=['resnet8', 'resnet14', 'resnet20', 'resnet32',
                                 'resnet44', 'resnet56', 'resnet110',
                                 'resnet8x4', 'resnet32x4',
                                 'wrn_16_1', 'wrn_16_2', 'wrn_40_1', 'wrn_40_2',
                                 'ResNet50', 'MobileNetV2'])
    parser.add_argument('--path_t', type=str, required=True)

    # ==================== 闭集子集参数 ====================
    parser.add_argument('--subset_id', type=int, default=0, choices=[0, 1, 2, 3, 4])

    # ==================== SeIKD 损失权重 (γ * CE + α * KL) ====================
    parser.add_argument('-r', '--gamma', type=float, default=1.0,
                        help='分类损失权重')
    parser.add_argument('-a', '--alpha', type=float, default=1.0,
                        help='SeIKD KL 散度损失权重')
    parser.add_argument('--kd_T', type=float, default=4.0,
                        help='KD 蒸馏温度 (DistillKL)')

    # ==================== 其他 ====================
    parser.add_argument('--trial', type=str, default='1')
    parser.add_argument('--seed', type=int, default=0)

    opt = parser.parse_args()

    if opt.model_s in ['MobileNetV2', 'ShuffleV1', 'ShuffleV2']:
        opt.learning_rate = 0.01

    opt.model_t = get_teacher_name(opt.path_t)
    opt.lr_decay_epochs = [int(x) for x in opt.lr_decay_epochs.split(',')]

    opt.model_name = (
        'S:{}_T:{}_seikd_closed_sub{}_r:{}_a:{}_T:{}_trial:{}'.format(
            opt.model_s, opt.model_t, opt.subset_id,
            opt.gamma, opt.alpha, opt.kd_T, opt.trial
        )
    )

    if hostname.startswith('visiongpu'):
        opt.model_path = '/path/to/my/student_model'
        opt.tb_path = '/path/to/my/student_tensorboards'
    else:
        opt.model_path = './save/student_model'
        opt.tb_path = './save/student_tensorboards'

    opt.tb_folder = os.path.join(opt.tb_path, opt.model_name)
    opt.save_folder = os.path.join(opt.model_path, opt.model_name)
    os.makedirs(opt.tb_folder, exist_ok=True)
    os.makedirs(opt.save_folder, exist_ok=True)

    return opt


def main():
    best_acc = 0
    opt = parse_option()

    set_random_seed(opt.seed, deterministic=True)
    logger = tb_logger.Logger(logdir=opt.tb_folder, flush_secs=2)

    # ==================== 加载数据 ====================
    if opt.dataset == 'cifar100':
        train_loader, val_loader, n_data, class_indices = \
            get_cifar100_closed_subset_dataloaders(
                subset_id=opt.subset_id,
                batch_size=opt.batch_size,
                num_workers=opt.num_workers
            )
        num_classes_student = CLASSES_PER_SUBSET  # 20
        num_classes_teacher = 100
    else:
        raise NotImplementedError(opt.dataset)

    # 让训练循环能拿到这两个量
    opt.num_classes_student = num_classes_student
    opt.class_indices = class_indices

    # ==================== 创建模型 ====================
    model_t = load_teacher(opt.path_t, num_classes_teacher)
    model_s = model_dict[opt.model_s](num_classes=num_classes_student)

    print("\n" + "=" * 60)
    print("SeIKD baseline 配置:")
    print("  教师: {} (100 类)".format(opt.model_t))
    print("  学生: {} ({} 类)".format(opt.model_s, num_classes_student))
    print("  子集: {} → 类别 {}~{}".format(
        opt.subset_id, class_indices[0], class_indices[-1]))
    print("  损失: gamma={} * CE + alpha={} * KL[sinkhorn(s), sinkhorn(t)]  T={}".format(
        opt.gamma, opt.alpha, opt.kd_T))
    print("=" * 60 + "\n")

    # ==================== 组装模块列表 ====================
    module_list = nn.ModuleList([])
    module_list.append(model_s)   # [0] 学生
    module_list.append(model_t)   # [-1] 教师

    trainable_list = nn.ModuleList([])
    trainable_list.append(model_s)

    # ==================== 损失函数 ====================
    criterion_cls = nn.CrossEntropyLoss()
    criterion_div = DistillKL(opt.kd_T)
    criterion_list = nn.ModuleList([])
    criterion_list.append(criterion_cls)   # [0] 分类损失
    criterion_list.append(criterion_div)   # [1] SeIKD KL 散度

    # ==================== 优化器 ====================
    optimizer = optim.SGD(
        trainable_list.parameters(),
        lr=opt.learning_rate,
        momentum=opt.momentum,
        weight_decay=opt.weight_decay,
    )

    # ==================== GPU ====================
    if torch.cuda.is_available():
        module_list.cuda()
        criterion_list.cuda()
        cudnn.benchmark = True

    # ==================== 训练 ====================
    for epoch in range(1, opt.epochs + 1):
        adjust_learning_rate(epoch, opt, optimizer)
        print("==> 训练中... Epoch {}/{}".format(epoch, opt.epochs))

        time1 = time.time()
        train_acc, train_loss = train_distill_seikd_closed(
            epoch, train_loader, module_list, criterion_list, optimizer, opt
        )
        time2 = time.time()
        print('Epoch {}, 耗时 {:.2f}s'.format(epoch, time2 - time1))

        # 评估
        test_acc, test_acc_top5, test_loss = validate(
            val_loader, model_s, criterion_cls, opt
        )

        # 日志
        logger.log_value('train_acc', train_acc, epoch)
        logger.log_value('train_loss', train_loss, epoch)
        logger.log_value('test_acc', test_acc, epoch)
        logger.log_value('test_loss', test_loss, epoch)
        logger.log_value('test_acc_top5', test_acc_top5, epoch)

        # 保存最佳
        if test_acc > best_acc:
            best_acc = test_acc
            state = {
                'epoch': epoch,
                'model': model_s.state_dict(),
                'best_acc': best_acc,
                'subset_id': opt.subset_id,
                'class_indices': class_indices,
            }
            save_file = os.path.join(
                opt.save_folder, '{}_best.pth'.format(opt.model_s))
            print('保存最佳模型! Acc: {:.2f}%'.format(best_acc))
            torch.save(state, save_file)

        # 定期 checkpoint
        if epoch % opt.save_freq == 0:
            print('==> 保存 checkpoint...')
            state = {
                'epoch': epoch,
                'model': model_s.state_dict(),
                'accuracy': test_acc,
                'optimizer': optimizer.state_dict(),
            }
            save_file = os.path.join(
                opt.save_folder, 'ckpt_epoch_{}.pth'.format(epoch))
            torch.save(state, save_file)

    print("\n训练完成! 最佳准确率: {:.2f}%".format(best_acc))

    state = {'opt': opt, 'model': model_s.state_dict()}
    save_file = os.path.join(
        opt.save_folder, '{}_last.pth'.format(opt.model_s))
    torch.save(state, save_file)


if __name__ == '__main__':
    main()
