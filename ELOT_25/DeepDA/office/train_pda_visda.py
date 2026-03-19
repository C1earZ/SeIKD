"""
DA training.
Adapted from m-POT by elot.

Stimulate partial domain adaptation: randomly discard some target classes.
"""

import argparse
import math
import os
import os.path as osp
import random

import lr_schedule
import network
import numpy as np
import ot
import pre_process as prep
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from data_list import BalancedBatchSampler, ImageList, ImageList_label
from torch.utils.data import DataLoader
from tqdm import tqdm

# pyang
import elot
import matplotlib.pyplot as plt
# plt.switch_backend('agg')
from matplotlib import gridspec

# pyang
# for shell
import sys
sys.path.append('/home/sunshine/PyProject/ELOT_nmi')
# print("\n".join(sys.path))


def image_classification_test(loader, model, test_10crop=True):
    all_output = []
    all_label = []
    dataset = loader["test"]

    with torch.no_grad():
        if test_10crop:
            iter_test = [iter(dataset[i]) for i in range(10)]
            # elot
            for _ in tqdm(range(len(dataset[0])), position=0):
            # for _ in tqdm(range(len(dataset[0]))):
                data = [iter_test[j].next() for j in range(10)]
                inputs = [data[j][0] for j in range(10)]
                labels = data[0][1]
                for j in range(10):
                    inputs[j] = inputs[j].cuda()
                labels = labels
                outputs = []
                for j in range(10):
                    _, predict_out = model(inputs[j])
                    predict_out = nn.Softmax(dim=1)(predict_out)
                    outputs.append(predict_out)
                outputs = sum(outputs) / 10
                all_output.append(outputs.float().cpu())
                all_label.append(labels.float())
        else:
            iter_test = iter(dataset)
            for _ in tqdm(range(len(dataset))):
                data = iter_test.next()
                inputs = data[0]
                labels = data[1]
                inputs = inputs.cuda()
                _, outputs = model(inputs)
                outputs = nn.Softmax(dim=1)(outputs)
                all_output.append(outputs.float().cpu())
                all_label.append(labels.float())

    all_output = torch.cat(all_output, 0)
    all_label = torch.cat(all_label, 0)
    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])
    return accuracy


def train(config):
    # set pre-process
    prep_dict = {}
    prep_config = config["prep"]
    prep_dict["source"] = prep.image_train(**config["prep"]["params"])
    prep_dict["target"] = prep.image_train(**config["prep"]["params"])
    if prep_config["test_10crop"]:
        prep_dict["test"] = prep.image_test_10crop(**config["prep"]["params"])
    else:
        prep_dict["test"] = prep.image_test(**config["prep"]["params"])

    # prepare data
    dsets = {}
    dset_loaders = {}
    data_config = config["data"]
    train_bs = data_config["source"]["batch_size"]
    test_bs = data_config["test"]["batch_size"]

    source_list = ["." + i for i in open(data_config["source"]["list_path"]).readlines()]
    target_list = ["." + i for i in open(data_config["target"]["list_path"]).readlines()]

    dsets["source"] = ImageList(source_list, transform=prep_dict["source"])
    if config["args"].stratify_source:
        source_labels = torch.zeros((len(dsets["source"])))

        for i, data in tqdm(enumerate(source_list)):
            source_labels[i] = int(data.split()[1])

        source_sampler = BalancedBatchSampler(source_labels, batch_size=train_bs)
        dset_loaders["source"] = DataLoader(
            dsets["source"], batch_sampler=source_sampler, num_workers=config["args"].num_worker
        )
    else:
        dset_loaders["source"] = DataLoader(
            dsets["source"], batch_size=train_bs, shuffle=True, num_workers=config["args"].num_worker, drop_last=True
        )
    dsets["target"] = ImageList(target_list, transform=prep_dict["target"])
    dset_loaders["target"] = DataLoader(
        dsets["target"], batch_size=train_bs, shuffle=True, num_workers=config["args"].num_worker, drop_last=True
    )
    print("source dataset len:", len(dsets["source"]))
    print("target dataset len:", len(dsets["target"]))

    if prep_config["test_10crop"]:
        for i in range(10):
            test_list = ["." + i for i in open(data_config["test"]["list_path"]).readlines()]
            dsets["test"] = [ImageList(test_list, transform=prep_dict["test"][i]) for i in range(10)]
            dset_loaders["test"] = [
                DataLoader(dset, batch_size=test_bs, shuffle=False, num_workers=config["args"].num_worker)
                for dset in dsets["test"]
            ]
    else:
        test_list = ["." + i for i in open(data_config["test"]["list_path"]).readlines()]
        dsets["test"] = ImageList(test_list, transform=prep_dict["test"])
        dset_loaders["test"] = DataLoader(
            dsets["test"], batch_size=test_bs, shuffle=False, num_workers=config["args"].num_worker
        )

    dsets["target_label"] = ImageList_label(target_list, transform=prep_dict["target"])
    dset_loaders["target_label"] = DataLoader(
        dsets["target_label"],
        batch_size=test_bs,
        shuffle=False,
        num_workers=config["args"].num_worker,
        drop_last=False,
    )

    class_num = config["network"]["params"]["class_num"]

    # set base network
    net_config = config["network"]
    base_network = net_config["name"](**net_config["params"])
    base_network = base_network.cuda()
    if config["restore_path"]:
        checkpoint = torch.load(osp.join(config["restore_path"], "best_model.pth"))["base_network"]
        ckp = {}
        for k, v in checkpoint.items():
            if "module" in k:
                ckp[k.split("module.")[-1]] = v
            else:
                ckp[k] = v
        base_network.load_state_dict(ckp)
        log_str = "successfully restore from {}".format(osp.join(config["restore_path"], "best_model.pth"))
        config["out_file"].write(log_str + "\n")
        config["out_file"].flush()
        print(log_str)

    parameter_list = base_network.get_parameters()

    # set optimizer
    optimizer_config = config["optimizer"]
    optimizer = optimizer_config["type"](parameter_list, **(optimizer_config["optim_params"]))
    param_lr = []
    for param_group in optimizer.param_groups:
        param_lr.append(param_group["lr"])
    schedule_param = optimizer_config["lr_param"]
    lr_scheduler = lr_schedule.schedule_dict[optimizer_config["lr_type"]]

    gpus = config["gpu"].split(",")
    if len(gpus) > 1:
        base_network = nn.DataParallel(base_network, device_ids=[int(i) for i in range(len(gpus))])

    # train
    use_bomb = config["use_bomb"]
    ot_type = config["ot_type"]
    k = config["k"]
    eta1 = config["eta1"]
    eta2 = config["eta2"]
    epsilon = config["epsilon"]
    be = config["be"]
    tau = config["tau"]
    mass = config["mass"]
    best_step = 0
    best_acc = 0.0
    iter_source = iter(dset_loaders["source"])
    iter_target = iter(dset_loaders["target"])

    for id_iter in tqdm(range(config["num_iterations"]), total=config["num_iterations"]):
        # elot
        # if id_iter % config["test_interval"] == config["test_interval"] - 1 or id_iter == id_iter_best + 1:
        if id_iter % config["test_interval"] == config["test_interval"] - 1:
            base_network.eval()
            temp_acc = image_classification_test(dset_loaders, base_network, test_10crop=prep_config["test_10crop"])
            temp_model = base_network  # nn.Sequential(base_network)
            if temp_acc > best_acc:
                best_step = id_iter
                best_acc = temp_acc
                best_model = temp_model
                checkpoint = {"base_network": best_model.state_dict()}
                torch.save(checkpoint, osp.join(config["output_path"], "best_model.pth"))
                print("\n##########     save the best model.    #############\n")
            log_str = "iter: {:05d}, precision: {:.5f}".format(id_iter, temp_acc)
            config["out_file"].write(log_str + "\n")
            config["out_file"].flush()
            print(log_str)

        if id_iter >= config["stop_step"]:
            log_str = "method {}, iter: {:05d}, precision: {:.5f}".format(config["output_path"], best_step, best_acc)
            config["final_log"].write(log_str + "\n")
            config["final_log"].flush()
            break

        # train one iter
        base_network.train()
        xs_mb_all, ys_mb_all, xt_mb_all = [], [], []
        # pyang
        yt_mb_all = []

        for _ in range(k):
            try:
                xs_mb, ys_mb = next(iter_source)
                # pyang
                xt_mb, yt_mb = next(iter_target)
                # xt_mb, _ = next(iter_target)
            except StopIteration:
                iter_source = iter(dset_loaders["source"])
                iter_target = iter(dset_loaders["target"])
                xs_mb, ys_mb = next(iter_source)
                # pyang
                xt_mb, yt_mb = next(iter_target)
                # xt_mb, _ = next(iter_target)
            xs_mb_all.append(xs_mb)
            ys_mb_all.append(ys_mb)
            xt_mb_all.append(xt_mb)
            # pyang
            yt_mb_all.append(yt_mb)
        list_transfer_loss = []

        if use_bomb:
            # Forward
            with torch.no_grad():
                for i in range(k):
                    xs_mb = xs_mb_all[i].cuda()
                    ys_mb = ys_mb_all[i].cuda()
                    g_xs_mb, f_g_xs_mb = base_network(xs_mb)

                    for j in range(k):
                        xt_mb = xt_mb_all[j].cuda()
                        g_xt_mb, f_g_xt_mb = base_network(xt_mb)
                        pred_xt = F.softmax(f_g_xt_mb, 1)
                        ys_oh = F.one_hot(ys_mb, num_classes=class_num).float()
                        M_embed = torch.cdist(g_xs_mb, g_xt_mb) ** 2
                        M_sce = -torch.mm(ys_oh, torch.transpose(torch.log(pred_xt), 0, 1))
                        M = eta1 * M_embed + eta2 * M_sce
                        a, b = ot.unif(g_xs_mb.size(0)), ot.unif(g_xt_mb.size(0))
                        M_cpu = M.detach().cpu().numpy()
                        if ot_type == "balanced":
                            if epsilon == 0:
                                pi = ot.emd(a, b, M_cpu)
                            else:
                                pi = ot.sinkhorn(a, b, M_cpu, epsilon)
                        elif ot_type == "unbalanced":
                            pi = ot.unbalanced.sinkhorn_knopp_unbalanced(a, b, M_cpu, epsilon, tau)
                        elif ot_type == "partial":
                            if epsilon == 0:
                                pi = ot.partial.partial_wasserstein(a, b, M_cpu, mass)
                            else:
                                pi = ot.partial.entropic_partial_wasserstein(a, b, M_cpu, m=mass, reg=epsilon)
                        pi = torch.from_numpy(pi).float().cuda()
                        transfer_loss = torch.sum(pi * M)
                        list_transfer_loss.append(transfer_loss)
                # Solving kxk OT
                big_C = torch.stack(list_transfer_loss).view(k, k)
                if be == 0:
                    plan = ot.emd([], [], big_C.detach().cpu().numpy())
                else:
                    plan = ot.sinkhorn([], [], big_C.detach().cpu().numpy(), reg=be)
                mapping = np.argmax(plan, axis=1)

            # Reforward
            optimizer = lr_scheduler(optimizer, id_iter, **schedule_param)
            optimizer.zero_grad()

            for i in range(k):
                j = mapping[i]
                total_loss = 0
                xs_mb = xs_mb_all[i].cuda()
                ys_mb = ys_mb_all[i].cuda()
                g_xs_mb, f_g_xs_mb = base_network(xs_mb)
                # Classifier loss
                classifier_loss = 1.0 / k * nn.CrossEntropyLoss()(f_g_xs_mb, ys_mb)
                total_loss += classifier_loss
                xt_mb = xt_mb_all[j].cuda()
                g_xt_mb, f_g_xt_mb = base_network(xt_mb)
                pred_xt = F.softmax(f_g_xt_mb, 1)
                ys_oh = F.one_hot(ys_mb, num_classes=class_num).float()
                M_embed = torch.cdist(g_xs_mb, g_xt_mb) ** 2
                M_sce = -torch.mm(ys_oh, torch.transpose(torch.log(pred_xt), 0, 1))
                M = eta1 * M_embed + eta2 * M_sce
                a, b = ot.unif(g_xs_mb.size(0)), ot.unif(g_xt_mb.size(0))
                M_cpu = M.detach().cpu().numpy()
                if ot_type == "balanced":
                    if epsilon == 0:
                        pi = ot.emd(a, b, M_cpu)
                    else:
                        pi = ot.sinkhorn(a, b, M_cpu, epsilon)
                elif ot_type == "unbalanced":
                    pi = ot.unbalanced.sinkhorn_knopp_unbalanced(a, b, M_cpu, epsilon, tau)
                elif ot_type == "partial":
                    if epsilon == 0:
                        pi = ot.partial.partial_wasserstein(a, b, M_cpu, mass)
                    else:
                        pi = ot.partial.entropic_partial_wasserstein(a, b, M_cpu, m=mass, reg=epsilon)
                pi = torch.from_numpy(pi).float().cuda()
                transfer_loss = torch.sum(pi * M)
                transfer_loss = plan[i, j] * transfer_loss
                total_loss += transfer_loss
                total_loss.backward()

            optimizer.step()
        else:
            optimizer = lr_scheduler(optimizer, id_iter, **schedule_param)
            optimizer.zero_grad()

            for i in range(k):
                total_loss = 0
                xs_mb = xs_mb_all[i].cuda()
                ys_mb = ys_mb_all[i].cuda()
                g_xs_mb, f_g_xs_mb = base_network(xs_mb)
                # Classifier loss
                classifier_loss = 1.0 / k * nn.CrossEntropyLoss()(f_g_xs_mb, ys_mb)
                total_loss += classifier_loss
                xt_mb = xt_mb_all[i].cuda()
                # pyang
                yt_mb = yt_mb_all[i].cuda()
                # stimulate partial domain adaptation
                # if id_iter % config["test_interval"] == config["test_interval"] - 1:
                # if id_iter > 300 and id_iter % 10 == 1:
                # # if id_iter > 1 and id_iter % 10 == 1:
                #     base_network.eval()
                #     # hard-coding for visda only.
                #     # discard the last classes in target domain, classes for visda is 0-11
                #     index_sel = torch.nonzero(yt_mb < 11).squeeze()
                #     yt_mb = torch.index_select(yt_mb, 0, index_sel)
                #     xt_mb = torch.index_select(xt_mb, 0, index_sel)
                # else:
                #     base_network.train()

                # elot
                g_xt_mb, f_g_xt_mb = base_network(xt_mb)
                pred_xt = F.softmax(f_g_xt_mb, 1)
                ys_oh = F.one_hot(ys_mb, num_classes=class_num).float()
                M_embed = torch.cdist(g_xs_mb, g_xt_mb) ** 2
                M_sce = -torch.mm(ys_oh, torch.transpose(torch.log(pred_xt), 0, 1))
                M = eta1 * M_embed + eta2 * M_sce
                a, b = ot.unif(g_xs_mb.size(0)), ot.unif(g_xt_mb.size(0))
                M_cpu = M.detach().cpu().numpy()
                if ot_type == "balanced":
                    if epsilon == 0:
                        pi = ot.emd(a, b, M_cpu)
                    else:
                        pi = ot.sinkhorn(a, b, M_cpu, epsilon)
                elif ot_type == "unbalanced":
                    pi = ot.unbalanced.sinkhorn_knopp_unbalanced(a, b, M_cpu, epsilon, tau)
                elif ot_type == "partial":
                    if epsilon == 0:
                        pi = ot.partial.partial_wasserstein(a, b, M_cpu, mass)
                    else:
                        pi = ot.partial.entropic_partial_wasserstein(a, b, M_cpu, m=mass, reg=epsilon)
                elif ot_type == "elot":
                    # elot
                    # label-wise cost: y^T*tanh(f)
                    # M_cond = -torch.mm(ys_oh, torch.transpose(torch.tanh(pred_xt), 0, 1))
                    # aot
                    # label-wise cost: y^T*f
                    M_cond = -torch.mm(ys_oh, torch.transpose(pred_xt, 0, 1))
                    # w/o softmax
                    # M_cond = -torch.mm(f_g_xs_mb, torch.transpose(f_g_xt_mb, 0, 1))
                    # normalize
                    # M_embed = (M_embed - torch.mean(M_embed)) / torch.std(M_embed)
                    M = eta1 * M_embed + eta2 * M_cond
                    M_cpu = M.detach().cpu().numpy()
                    if id_iter <= 3:
                        # full mass-preserving ot
                        if epsilon == 0:
                            pi = ot.emd(a, b, M_cpu)
                        else:
                            pi = ot.sinkhorn(a, b, M_cpu, reg=epsilon)
                    else:
                        # elot solver
                        if epsilon == 0:
                            pi = elot.elot_emd(a, b, M_cpu)
                        else:
                            pi = elot.elot_entropic(a, b, M_cpu, reg=epsilon)
                    # elot
                    # use transformed target domain data to train classifier
                    if id_iter > config["test_interval"]:
                        # perform standard barycentric mapping
                        transp = pi / (pi.sum(1)[:, None] + 0.00000001)
                        # set nans to 0
                        transp[~ np.isfinite(transp)] = 0
                        # compute transported samples
                        xt_mb_mt = xt_mb.reshape(xt_mb.shape[0], -1)
                        transp_xs = torch.mm(torch.from_numpy(transp).float().cuda(), xt_mb_mt)
                        # transp_xs = transp_xs.reshape(xt_mb.shape)
                        transp_xs = transp_xs.reshape(xs_mb.shape)
                        # retrain using transformed target data
                        g_transp_xs, f_g_transp_xs = base_network(transp_xs)
                        # Classifier loss
                        transp_classifier_loss = 1.0 / k * nn.CrossEntropyLoss()(f_g_transp_xs, ys_mb)
                        # elot distance
                        total_loss += transp_classifier_loss

                    if id_iter % config["test_interval"] == config["test_interval"] - 1:
                        # eta1 decay
                        eta1 = eta1 * 1.1
                        log_str = "iter: {:05d}, pi: {:.5f}".format(id_iter, pi.sum())
                        config["out_file"].write(log_str + "\n")
                        config["out_file"].flush()

                    # if id_iter > 300 and id_iter % 10 == 1:
                    if id_iter > 300:
                        # show heatmap of transport plan
                        pred_xt_label = torch.argmax(pred_xt, 1)
                        ysv, ysi = ys_mb.sort()
                        ytv, yti = yt_mb.sort()
                        pi_hm = pi[ysi.cpu(), :]
                        pi_hm = pi_hm[:, yti.cpu()]
                        err_indice = torch.nonzero(yt_mb != pred_xt_label)
                        accuracy_batch = 1 - err_indice.shape[0] / train_bs
                        if accuracy_batch >= 0.75:
                            # ------------ plot heatmap of OT plan ---------
                            cnum = int(train_bs / class_num)
                            im = plt.imshow(pi_hm, cmap='hot_r', interpolation='nearest')
                            plt.colorbar(im, location='right', fraction=0.05, pad=0.05)
                            plt.title('Heatmap of OT Plan (mass=%.4f, accuracy=%.4f)' % (pi.sum(), accuracy_batch))
                            plt.ylabel('Source')
                            plt.xlabel('Target')
                            plt.xticks(np.arange(0, train_bs + 1, cnum))
                            plt.yticks(np.arange(0, train_bs + 1, cnum))
                            plt.xlim((0, train_bs))
                            plt.ylim((0, train_bs))
                            plt.gca().invert_yaxis()
                            _, rows = torch.unique(ysv.cpu(), return_counts=True)
                            ytv_unique, cols = torch.unique(ytv.cpu(), return_counts=True)
                            row = 0
                            col = 0
                            for rr in range(rows.shape[0]):
                                row = row + rows[rr].item()
                                if rr < rows.shape[0]-1:
                                    plt.axhline(y=row, ls=":", c="green")
                            for cc in range(cols.shape[0]):
                                col = col + cols[cc].item()
                                # has bug: if the count is 0, draw the same line.
                                if cc < cols.shape[0]-1:
                                    plt.axvline(x=col, ls=":", c="green")
                            plt.tight_layout()
                            plt.savefig(os.path.join(config["output_path"], f'ot_heatmap_epoch_{id_iter}.png'))
                            plt.savefig(os.path.join(config["output_path"], f'ot_heatmap_epoch_{id_iter}.pdf'))
                            # plt.show(block=True)
                            plt.close()
                            # ----------- plot label-wise heatmap of OT plan ---------------
                            pi_blocks = torch.zeros(class_num, class_num)
                            row = 0
                            for rr in range(rows.shape[0]):
                                row2 = row + rows[rr].item()
                                col = 0
                                cpos = 0
                                cc = 0
                                while cpos < class_num:
                                    if cpos != ytv_unique[cc]:
                                        pi_blocks[rr, cpos] = 0
                                    else:
                                        col2 = col + cols[cc].item()
                                        pi_blocks[rr, cpos] = pi_hm[row:row2, col:col2].sum()
                                        col = col + cols[cc].item()
                                        cc += 1
                                    cpos += 1
                                row = row + rows[rr].item()
                            pi_s = pi_blocks.sum(dim=1)
                            pi_t = pi_blocks.sum(dim=0)
                            # plot label-wise heatmap
                            plt.figure(figsize=(6, 8))
                            grid = plt.GridSpec(4, 3, wspace=0.5, hspace=0.5)
                            plt.subplot(grid[0:3, :])
                            im = plt.imshow(pi_blocks, cmap='hot_r', interpolation='nearest')
                            plt.colorbar(im, location='right', fraction=0.0455, pad=0.0455)
                            plt.title('Heatmap of Label-wise OT Plan \n(mass=%.4f, accuracy=%.4f)' % (pi.sum(), accuracy_batch))
                            plt.ylabel('Source')
                            plt.xlabel('Target')
                            plt.xticks(np.arange(0, class_num))
                            plt.yticks(np.arange(0, class_num))
                            plt.xlim((-0.5, class_num-0.5))
                            plt.ylim((-0.5, class_num-0.5))
                            plt.gca().invert_yaxis()
                            # --------  plot bars of label-wise OT mass  -------------
                            plt.subplot(grid[3, :])
                            x = np.arange(class_num)
                            width = 0.2
                            plt.bar(x - width/2, pi_s, width, label='source')
                            plt.bar(x + width/2, pi_t, width, label='target')
                            plt.axhline(y=pi.sum()/class_num, ls=":", c="green")
                            plt.ylabel('Mass')
                            plt.xlabel('Labels')
                            plt.xticks(x)
                            plt.ylim((0, 0.20))
                            plt.legend()
                            plt.tight_layout()
                            plt.savefig(os.path.join(config["output_path"], f'ot_label_heatmap_epoch_{id_iter}.png'))
                            plt.savefig(os.path.join(config["output_path"], f'ot_label_heatmap_epoch_{id_iter}.pdf'))
                            plt.close()


                    # if id_iter > 300 and id_iter % 10 == 1:
                    #     # show heatmap of transport plan
                    #     pred_xt_label = torch.argmax(pred_xt, 1)
                    #     ysv, ysi = ys_mb.sort()
                    #     predv, predi = pred_xt_label.sort()
                    #     ytv = yt_mb[predi.cpu()]
                    #     pi_hm = pi[ysi.cpu(), :]
                    #     pi_hm = pi_hm[:, predi.cpu()]
                    #     err_indice = torch.nonzero(ytv != predv)
                    #     accuracy_batch = 1 - err_indice.shape[0] / train_bs
                    #     if accuracy_batch >= 0.7:
                    #         cnum = int(train_bs / class_num)
                    #         err_labels = ytv[err_indice] * cnum + int(cnum / 2)
                    #         # plot one figure
                    #         # plt.figure(figsize=(8, 8))
                    #         plt.imshow(pi_hm, cmap='hot_r', interpolation='nearest')
                    #         plt.colorbar(location='right', fraction=0.05, pad=0.05)
                    #         plt.title('Heatmap of OT Plan (mass=%.4f, accuracy=%.4f)' % (pi.sum(), accuracy_batch))
                    #         plt.xticks(np.arange(0, train_bs + 1, cnum))
                    #         plt.yticks(np.arange(0, train_bs + 1, cnum))
                    #         plt.xlim((0, train_bs))
                    #         plt.ylim((0, train_bs))
                    #         plt.gca().invert_yaxis()
                    #         plt.scatter(err_indice.cpu(), err_labels.cpu(), s=30, marker='+')
                    #         _, rows = torch.unique(ysv.cpu(), return_counts=True)
                    #         _, cols = torch.unique(predv.cpu(), return_counts=True)
                    #         row = 0
                    #         col = 0
                    #         for rr in range(rows.shape[0]-1):
                    #             row = row + rows[rr].item()
                    #             plt.axhline(y=row, ls=":", c="green")
                    #         for cc in range(cols.shape[0]-1):
                    #             col = col + cols[cc].item()
                    #             plt.axvline(x=col, ls=":", c="green")
                    #         plt.tight_layout()
                    #         plt.savefig(os.path.join(config["output_path"], f'ot_heatmap_epoch_{id_iter}.png'))
                    #         plt.savefig(os.path.join(config["output_path"], f'ot_heatmap_epoch_{id_iter}.pdf'))
                    #         # plt.show(block=True)
                    #         plt.close()

                pi = torch.from_numpy(pi).float().cuda()
                transfer_loss = torch.sum(pi * M)
                transfer_loss = 1.0 / k * transfer_loss
                total_loss += transfer_loss
                total_loss.backward()

            optimizer.step()

    checkpoint = {"base_network": temp_model.state_dict()}
    torch.save(checkpoint, osp.join(config["output_path"], "final_model.pth"))
    return best_acc


if __name__ == "__main__":

    def str2bool(v):
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Unsupported value encountered.")

    parser = argparse.ArgumentParser(description="Conditional Domain Adversarial Network")
    parser.add_argument("--gpu_id", type=str, nargs="?", default="0", help="device id to run")
    parser.add_argument(
        "--net",
        type=str,
        default="ResNet50",
        choices=[
            "ResNet18",
            "ResNet34",
            "ResNet50",
            "ResNet101",
            "ResNet152",
            "VGG11",
            "VGG13",
            "VGG16",
            "VGG19",
            "VGG11BN",
            "VGG13BN",
            "VGG16BN",
            "VGG19BN",
            "AlexNet",
        ],
    )
    parser.add_argument(
        "--dset",
        type=str,
        default="office",
        choices=["office", "image-clef", "visda", "office-home"],
        help="The dataset or source dataset used",
    )
    parser.add_argument(
        "--s_dset_path", type=str, default="./data/office/amazon_31_list.txt", help="The source dataset path list"
    )
    parser.add_argument(
        "--stratify_source", action="store_true", help="whether to use a stratified sampling on minibatches"
    )
    parser.add_argument(
        "--t_dset_path", type=str, default="./data/office/webcam_10_list.txt", help="The target dataset path list"
    )
    parser.add_argument("--test_interval", type=int, default=500, help="interval of two continuous test phase")
    parser.add_argument(
        "--output_dir", type=str, default="san", help="output directory of our model (in ../snapshot directory)"
    )
    parser.add_argument(
        "--restore_dir", type=str, default=None, help="restore directory of our model (in ../snapshot directory)"
    )
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=36, help="training batch size")
    parser.add_argument("--cos_dist", type=str2bool, default=False, help="the classifier uses cosine similarity.")
    parser.add_argument("--stop_step", type=int, default=0, help="stop steps")
    parser.add_argument("--final_log", type=str, default=None, help="final_log file")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--num_worker", type=int, default=4)
    parser.add_argument("--test_10crop", type=str2bool, default=True)
    # --- OT parameters ---
    parser.add_argument(
        "--ot_type",
        type=str,
        default="balanced",
        # elot
        choices=["balanced", "unbalanced", "partial", "elot"],
        # choices=["balanced", "unbalanced", "partial"],
        help="Type of optimal transport",
    )
    parser.add_argument("--eta1", type=float, default=0.1, help="weight of embedding loss")
    parser.add_argument("--eta2", type=float, default=0.1, help="weight of transportation loss")
    parser.add_argument("--epsilon", type=float, default=0.0, help="OT regularization coefficient")
    parser.add_argument("--tau", type=float, default=1.0, help="marginal penalization coeffidient")
    parser.add_argument("--mass", type=float, default=0.5, help="ratio of masses to be transported")
    parser.add_argument("--use_bomb", action="store_true", help="whether to use BomB version")
    parser.add_argument("--be", type=float, default=0.0, help="OT regularization coefficient between mini-batches")
    parser.add_argument("--k", type=int, default=1, help="number of minibatches")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    args.gpu_id = "0,1"
    args.ot_type = "elot"

    # elot
    # visda dataset
    # comment the block if run the shell program
    args.dset = "visda"
    # args.output_dir = "VisDA_elot"
    # args.output_dir = "VisDA_aot"
    # args.output_dir = "VisDA_aot_pda_heatmap"
    # args.output_dir = "VisDA_debug_20240611"
    args.output_dir = "VisDA_aot_pda_heatmap_epsilon-0_r1"
    args.s_dset_path = "./data/visda-2017/train_list.txt"
    args.t_dset_path = "./data/visda-2017/validation_list.txt"
    args.eta1 = 0.01
    # elot
    # y^T*tanh(f)
    # args.eta2 = 2.4
    # y^T*f
    # args.eta2 = 2.4     # 0.75829
    # args.eta2 = 3       # 0.75845
    # args.eta2 = 2       #  0.76072
    # args.eta2 = 1       # 0.73214
    # args.eta2 = 1.9     # 0.75572
    args.eta2 = 1.8     # 0.77138，0.76898，0.76540
    # args.eta2 = 1.7     # 0.76963
    # args.eta2 = 1.6     # 0.73835
    # args.eta1 = 1
    # args.epsilon = 0.1
    args.epsilon = 0
    args.batch_size = 72

    # elot
    args.stratify_source = True
    args.test_interval = 200

    # set seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    # train config
    config = {}
    config["args"] = args
    config["gpu"] = args.gpu_id
    config["num_iterations"] = args.stop_step + 1
    config["test_interval"] = args.test_interval
    config["ot_type"] = args.ot_type
    config["eta1"] = args.eta1
    config["eta2"] = args.eta2
    config["epsilon"] = args.epsilon
    config["tau"] = args.tau
    config["mass"] = args.mass
    config["use_bomb"] = args.use_bomb
    config["be"] = args.be
    config["k"] = args.k
    config["output_for_test"] = True
    config["output_path"] = "snapshot/" + args.output_dir
    config["restore_path"] = "snapshot/" + args.restore_dir if args.restore_dir else None
    if os.path.exists(config["output_path"]):
        print("checkpoint dir exists, which will be removed")
        import shutil

        shutil.rmtree(config["output_path"], ignore_errors=True)
    if not os.path.isdir("snapshot/"):
        os.mkdir("snapshot/")
    os.mkdir(config["output_path"])
    config["out_file"] = open(osp.join(config["output_path"], "log.txt"), "w")

    config["prep"] = {"test_10crop": args.test_10crop, "params": {"resize_size": 256, "crop_size": 224}}

    if "ResNet" in args.net:
        net = network.ResNetFc
        config["network"] = {
            "name": net,
            "params": {
                "resnet_name": args.net,
                "use_bottleneck": True,
                "bottleneck_dim": 512,
                "new_cls": True,
                "cos_dist": args.cos_dist,
            },
        }
    elif "VGG" in args.net:
        config["network"] = {
            "name": network.VGGFc,
            "params": {"vgg_name": args.net, "use_bottleneck": True, "bottleneck_dim": 256, "new_cls": True},
        }

    config["optimizer"] = {
        "type": optim.SGD,
        "optim_params": {"lr": args.lr, "momentum": 0.9, "weight_decay": 0.0005, "nesterov": True},
        "lr_type": "inv",
        "lr_param": {"lr": args.lr, "gamma": 0.001, "power": 0.75},
    }

    config["dataset"] = args.dset
    test_bs = 4
    if config["dataset"] == "office":
        if (
            ("amazon" in args.s_dset_path and "webcam" in args.t_dset_path)
            or ("webcam" in args.s_dset_path and "dslr" in args.t_dset_path)
            or ("webcam" in args.s_dset_path and "amazon" in args.t_dset_path)
            or ("dslr" in args.s_dset_path and "amazon" in args.t_dset_path)
        ):
            config["optimizer"]["lr_param"]["lr"] = 0.001  # optimal parameters
        elif ("amazon" in args.s_dset_path and "dslr" in args.t_dset_path) or (
            "dslr" in args.s_dset_path and "webcam" in args.t_dset_path
        ):
            config["optimizer"]["lr_param"]["lr"] = 0.0003  # optimal parameters
            args.stop_step = 20000
        else:
            config["optimizer"]["lr_param"]["lr"] = 0.001
        config["network"]["params"]["class_num"] = 31
        args.stop_step = 20000
    elif config["dataset"] == "office-home":
        config["optimizer"]["lr_param"]["lr"] = 0.001  # optimal parameters
        config["network"]["params"]["class_num"] = 65
        test_bs = 10
    elif config["dataset"] == "visda":
        config["optimizer"]["lr_param"]["lr"] = 0.001  # optimal parameters
        config["network"]["params"]["class_num"] = 12
        # elot
        test_bs = 108
        # test_bs = 61
    else:
        raise ValueError("Dataset has not been implemented.")

    config["data"] = {
        "source": {"list_path": args.s_dset_path, "batch_size": args.batch_size},
        "target": {"list_path": args.t_dset_path, "batch_size": args.batch_size},
        "test": {"list_path": args.t_dset_path, "batch_size": test_bs},
    }

    # elot
    args.stop_step = 2000
    # args.stop_step = 5000
    config["num_iterations"] = args.stop_step + 1
    args.lr = 0.0005

    if args.lr != 0.001:
        config["optimizer"]["lr_param"]["lr"] = args.lr
        config["optimizer"]["lr_param"]["gamma"] = 0.001
    config["out_file"].write(str(config) + "\n")
    config["out_file"].flush()
    if args.stop_step == 0:
        config["stop_step"] = 10000
    else:
        config["stop_step"] = args.stop_step
    if args.final_log is None:
        config["final_log"] = open("log.txt", "a")
    else:
        config["final_log"] = open(args.final_log, "a")
    train(config)
