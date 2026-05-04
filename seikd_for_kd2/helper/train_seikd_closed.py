# ============================================================
# train_seikd_closed.py - SeIKD + FitNet 闭集蒸馏训练循环
#
# 放置位置: KD_2/helper/train_seikd_closed.py
#
# 总损失:
#     L = γ · L_cls + β_feat · L_feat + α · L_div
#       L_cls : 学生 logits 与 0..K-1 真实标签的交叉熵
#       L_feat: HintLoss(MSE) on ConvReg(feat_s[hint]) vs feat_t[hint]
#       L_div : DistillKL( sinkhorn(logit_s, target),
#                          sinkhorn(logit_t[:, S:S+K], target) )
#               其中 S = subset_id * K, K = num_classes_student (=20)
#
# 子集划分 (与 KD_2 cifar100 数据集保持一致):
#   subset 0: classes  0..19
#   subset 1: classes 20..39
#   subset 2: classes 40..59
#   subset 3: classes 60..79
#   subset 4: classes 80..99
# ============================================================

from __future__ import print_function, division

import sys
import time
import torch
import torch.optim as optim

from .util import AverageMeter, accuracy
from distiller_zoo.SeIKD_closed import sinkhorn
from distiller_zoo.FitNet import HintLoss


# ============================================================
# ConvReg 预训练 (FitNet 原论文两阶段)
# ============================================================

def pretrain_conv_reg(model_s, model_t, conv_reg, train_loader, opt,
                      logger, num_epochs=30, lr=None):
    """
    冻结学生/教师主干, 只用 HintLoss 把 ConvReg 训到能对齐中间特征,
    然后再开始正式蒸馏。
    """
    print("\n" + "=" * 60)
    print("FitNet ConvReg 预训练 ({} epochs, hint_layer={})".format(
        num_epochs, opt.hint_layer))
    print("=" * 60)

    if lr is None:
        lr = opt.learning_rate

    model_t.eval()
    model_s.eval()
    conv_reg.train()

    reg_optimizer = optim.SGD(
        conv_reg.parameters(),
        lr=lr,
        momentum=opt.momentum,
        weight_decay=opt.weight_decay,
    )

    hint_criterion = HintLoss()
    if torch.cuda.is_available():
        hint_criterion = hint_criterion.cuda()

    batch_time = AverageMeter()
    losses = AverageMeter()

    for epoch in range(1, num_epochs + 1):
        batch_time.reset()
        losses.reset()
        end = time.time()

        for idx, data in enumerate(train_loader):
            input, target, index = data
            input = input.float()
            if torch.cuda.is_available():
                input = input.cuda()

            with torch.no_grad():
                feat_s, _ = model_s(input, is_feat=True, preact=False)
                feat_t, _ = model_t(input, is_feat=True, preact=False)
                feat_s = [f.detach() for f in feat_s]
                feat_t = [f.detach() for f in feat_t]

            f_s = conv_reg(feat_s[opt.hint_layer])
            f_t = feat_t[opt.hint_layer]
            loss = hint_criterion(f_s, f_t)

            reg_optimizer.zero_grad()
            loss.backward()
            reg_optimizer.step()

            losses.update(loss.item(), input.size(0))
            batch_time.update(time.time() - end)
            end = time.time()

        if logger is not None:
            logger.log_value('conv_reg_pretrain_loss', losses.avg, epoch)

        print('ConvReg 预训练 Epoch [{}/{}]\t'
              'Time {batch_time.avg:.3f}\t'
              'Loss {losses.avg:.4f}'.format(
              epoch, num_epochs,
              batch_time=batch_time, losses=losses))
        sys.stdout.flush()

    print("ConvReg 预训练完成!\n")


# ============================================================
# 主训练循环: CE + FitNet + SeIKD KL
# ============================================================

def train_distill_seikd_closed(epoch, train_loader, module_list,
                               criterion_list, optimizer, opt):
    """
    一个 epoch 的 SeIKD + FitNet 闭集蒸馏训练

    参数:
        module_list:    [student, conv_reg, teacher]
        criterion_list: [CrossEntropyLoss, DistillKL, HintLoss]
        opt: 超参, 需含
            gamma, alpha, beta_feat       : 三项损失权重
            num_classes_student (K=20)    : 闭集类别数
            subset_id                     : 0..4
            hint_layer                    : FitNet 对齐层索引
            sinkhorn_eps, sinkhorn_iters  : SeIKD 损失超参
            print_freq
    """
    # 训练 / 评估模式
    for module in module_list:
        module.train()
    module_list[-1].eval()  # 教师固定

    model_s = module_list[0]
    conv_reg = module_list[1]
    model_t = module_list[-1]

    criterion_cls = criterion_list[0]
    criterion_div = criterion_list[1]
    criterion_hint = criterion_list[2]

    K = opt.num_classes_student
    teacher_start = opt.subset_id * K
    teacher_end = teacher_start + K

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_cls = AverageMeter()
    losses_feat = AverageMeter()
    losses_div = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    end = time.time()
    for idx, data in enumerate(train_loader):
        input, target, index = data
        data_time.update(time.time() - end)

        input = input.float()
        if torch.cuda.is_available():
            input = input.cuda()
            target = target.cuda()

        # ===================== 前向 =====================
        feat_s, logit_s = model_s(input, is_feat=True, preact=False)
        with torch.no_grad():
            feat_t, logit_t = model_t(input, is_feat=True, preact=False)
            feat_t = [f.detach() for f in feat_t]

        # 教师 logits 切到当前 subset 对应的连续 K 列
        # subset_id=0 → [:,0:20], subset_id=1 → [:,20:40], ...
        logit_t_sub = logit_t[:, teacher_start:teacher_end]

        # ===================== 三项损失 =====================
        # 1) 分类
        loss_cls = criterion_cls(logit_s, target)

        # 2) FitNet 中间特征对齐
        f_s = conv_reg(feat_s[opt.hint_layer])
        f_t = feat_t[opt.hint_layer]
        loss_feat = criterion_hint(f_s, f_t)

        # 3) SeIKD: 学生/教师传输矩阵之间的 KL
        p_s = sinkhorn(logit_s, target, num_classes=K,
                       epsilon=opt.sinkhorn_eps,
                       num_iters=opt.sinkhorn_iters)
        p_t = sinkhorn(logit_t_sub, target, num_classes=K,
                       epsilon=opt.sinkhorn_eps,
                       num_iters=opt.sinkhorn_iters)
        loss_div = criterion_div(p_s, p_t)

        loss = (opt.gamma * loss_cls
                + opt.beta_feat * loss_feat
                + opt.alpha * loss_div)

        # ===================== 指标 =====================
        acc1, acc5 = accuracy(logit_s, target, topk=(1, 5))
        losses.update(loss.item(), input.size(0))
        losses_cls.update(loss_cls.item(), input.size(0))
        losses_feat.update(loss_feat.item(), input.size(0))
        losses_div.update(loss_div.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        # ===================== 反向 =====================
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if idx % opt.print_freq == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'L_cls {lcls.val:.4f} L_feat {lfeat.val:.4f} '
                  'L_div {ldiv.val:.4f}\t'
                  'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Acc@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, idx, len(train_loader),
                batch_time=batch_time, data_time=data_time,
                loss=losses, lcls=losses_cls,
                lfeat=losses_feat, ldiv=losses_div,
                top1=top1, top5=top5))
            sys.stdout.flush()

    print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'
          .format(top1=top1, top5=top5))

    return top1.avg, losses.avg
