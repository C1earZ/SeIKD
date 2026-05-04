# ============================================================
# SeIKD_closed.py - SeIKD 闭集蒸馏损失 (baseline 复刻)
#
# 放置位置: KD_2/distiller_zoo/SeIKD_closed.py
#
# 设计原则:
#   严格对齐 SeIKD 论文与原仓库 helper/loops.py 中
#   train_distill_close + sinkhorn 的实现, 不引入 KD_2 的
#   ELOT/PCA/方阵投影/FitNet 等改动。
#
# 适配 KD_2 的差异点:
#   1. 学生分类头是 K (=20) 维, 已经对应闭集子集, 不再切片
#   2. 教师分类头是 100 维, 需用 class_indices 取出与学生匹配的
#      K 列 (SeIKD 原版直接 image[:, :20], 因为论文设置中闭集就是
#      前 20 类; 这里改成 class_indices 切片以兼容任意子集划分)
#   3. 训练集 target 已经被 dataloader remap 到 0..K-1
# ============================================================

from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinkhorn(image, label, num_classes):
    """
    SeIKD 原版 sinkhorn (loops.py 第 223-237 行) 的参数化复刻

    输入:
        image: (B, num_classes) 已对齐到闭集 K 类的 logits
        label: (B,) 闭集 0..num_classes-1 的标签
        num_classes: int, 闭集类别数 K (SeIKD 默认 20)
    输出:
        P: (B, B) 传输矩阵, P = diag(u) K_kernel diag(v)

    实现细节 (与 SeIKD 完全一致):
        K_kernel = exp(-image @ onehot(label).T / 4)   ε=4
        a = b = ones(B), 5 次 Sinkhorn 迭代, 1e-6 防除零
    """
    f_l = F.one_hot(label, num_classes=num_classes).float().to(image.device)
    K = torch.exp(-image @ f_l.T / 4)
    v = torch.ones(K.shape[0], device=image.device)
    a = torch.ones(K.shape[0], device=image.device)
    b = torch.ones(K.shape[0], device=image.device)
    for _ in range(5):
        u = torch.div(a, K @ v + 1e-6)
        v = torch.div(b, K.T @ u + 1e-6)
    return torch.diag(u) @ K @ torch.diag(v)


class DistillKL(nn.Module):
    """
    SeIKD 沿用的 Hinton KD KL 散度损失

    与原仓库 distiller_zoo/KD.py 实现保持一致:
        loss = KL(softmax(t/T) || log_softmax(s/T)) * T^2
    """
    def __init__(self, T):
        super(DistillKL, self).__init__()
        self.T = T

    def forward(self, y_s, y_t):
        p_s = F.log_softmax(y_s / self.T, dim=1)
        p_t = F.softmax(y_t / self.T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='sum') * (self.T ** 2) / y_s.shape[0]
        return loss
