# ============================================================
# train_seikd_closed.py - SeIKD 闭集蒸馏训练循环 (baseline)
#
# 放置位置: KD_2/helper/train_seikd_closed.py
#
# 总损失 (与 SeIKD 论文完全一致):
#     L = γ · L_cls + α · L_div
#       L_cls : 学生 logits 与 0..K-1 真实标签的交叉熵
#       L_div : DistillKL( sinkhorn(logit_s, target),
#                          sinkhorn(logit_t[:, class_indices], target) )
#
# 不含 FitNet/ConvReg 预训练/ELOT/CRD 等任何额外项。
# ============================================================

from __future__ import print_function, division

import sys
import time
import torch

from .util import AverageMeter, accuracy
from distiller_zoo.SeIKD_closed import sinkhorn


def train_distill_seikd_closed(epoch, train_loader, module_list,
                               criterion_list, optimizer, opt):
    """
    一个 epoch 的 SeIKD 闭集蒸馏训练

    参数:
        module_list:    [student, teacher]
        criterion_list: [CrossEntropyLoss, DistillKL]
        opt: 超参, 需含
            gamma, alpha            : 损失权重
            num_classes_student (K) : 闭集类别数 (=20)
            class_indices           : 长度 K 的 list/Tensor
            print_freq
    """
    # 训练 / 评估模式
    for module in module_list:
        module.train()
    module_list[-1].eval()  # 教师固定

    model_s = module_list[0]
    model_t = module_list[-1]

    criterion_cls = criterion_list[0]
    criterion_div = criterion_list[1]

    # class_indices 转为 LongTensor 并移到 GPU (一次性)
    class_indices = torch.as_tensor(opt.class_indices, dtype=torch.long)
    if torch.cuda.is_available():
        class_indices = class_indices.cuda()
    K = opt.num_classes_student

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_cls = AverageMeter()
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
        _, logit_s = model_s(input, is_feat=True, preact=False)
        with torch.no_grad():
            _, logit_t = model_t(input, is_feat=True, preact=False)

        # 教师 logits 切到与学生匹配的 K 列
        # (等价 SeIKD 原版的 image[:, :20], 但兼容任意 class_indices)
        logit_t_sub = logit_t[:, class_indices]

        # ===================== 损失 =====================
        loss_cls = criterion_cls(logit_s, target)

        # SeIKD 核心: 学生/教师传输矩阵之间的 KL 散度
        p_s = sinkhorn(logit_s, target, num_classes=K)
        p_t = sinkhorn(logit_t_sub, target, num_classes=K)
        loss_div = criterion_div(p_s, p_t)

        loss = opt.gamma * loss_cls + opt.alpha * loss_div

        # ===================== 指标 =====================
        acc1, acc5 = accuracy(logit_s, target, topk=(1, 5))
        losses.update(loss.item(), input.size(0))
        losses_cls.update(loss_cls.item(), input.size(0))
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
                  'L_cls {lcls.val:.4f} L_div {ldiv.val:.4f}\t'
                  'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Acc@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, idx, len(train_loader),
                batch_time=batch_time, data_time=data_time,
                loss=losses, lcls=losses_cls, ldiv=losses_div,
                top1=top1, top5=top5))
            sys.stdout.flush()

    print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'
          .format(top1=top1, top5=top5))

    return top1.avg, losses.avg
