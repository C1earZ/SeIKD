# ============================================================
# SeIKD_closed.py - SeIKD 闭集蒸馏损失 (baseline 复刻)
#
# 放置位置: KD_2/distiller_zoo/SeIKD_closed.py
#
# 与 SeIKD 论文 helper/loops.py 中 train_distill_close + sinkhorn
# 的实现严格对齐, 不引入 ELOT/PCA/方阵投影等任何改动。
#
# 调参口:
#   - epsilon       : Sinkhorn 熵正则系数 ε (SeIKD 默认 4)
#   - num_iters     : Sinkhorn 迭代次数   (SeIKD 默认 5)
#   - DistillKL.T   : KD 蒸馏温度
# ============================================================

from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn(image, label, num_classes, epsilon=4.0, num_iters=5):
    """
    SeIKD 原版 sinkhorn (loops.py 第 223-237 行) 的参数化复刻

    输入:
        image       : (B, num_classes) 已对齐到闭集 K 类的 logits
        label       : (B,) 闭集 0..num_classes-1 的标签
        num_classes : int, 闭集类别数 K (=20)
        epsilon     : float, Sinkhorn 熵正则系数 ε
        num_iters   : int, Sinkhorn 迭代次数
    输出:
        P : (B, B) 传输矩阵, P = diag(u) K_kernel diag(v)
    """
    f_l = F.one_hot(label, num_classes=num_classes).float().to(image.device)
    K = torch.exp(-image @ f_l.T / epsilon)
    v = torch.ones(K.shape[0], device=image.device)
    a = torch.ones(K.shape[0], device=image.device)
    b = torch.ones(K.shape[0], device=image.device)
    for _ in range(num_iters):
        u = torch.div(a, K @ v + 1e-6)
        v = torch.div(b, K.T @ u + 1e-6)
    return torch.diag(u) @ K @ torch.diag(v)


class DistillKL(nn.Module):
    """SeIKD 沿用的 Hinton KD KL 散度损失 (与原仓库 KD.py 一致)"""
    def __init__(self, T):
        super(DistillKL, self).__init__()
        self.T = T

    def forward(self, y_s, y_t):
        p_s = F.log_softmax(y_s / self.T, dim=1)
        p_t = F.softmax(y_t / self.T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='sum') * (self.T ** 2) / y_s.shape[0]
        return loss
