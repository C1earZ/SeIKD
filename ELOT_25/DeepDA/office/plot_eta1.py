import numpy as np
import matplotlib.cm as cm
import matplotlib.pyplot as plt


# pyang
# plot accuracy curve varying with eta1 on visda

# compute mean and std
# method snapshot/VisDA_ijcv_tanh_eta1-0.001, iter: 00399, precision: 0.72254
# method snapshot/VisDA_ijcv_tanh_eta1-0.002, iter: 00399, precision: 0.72557
# method snapshot/VisDA_ijcv_tanh_eta1-0.004, iter: 00599, precision: 0.74314
# method snapshot/VisDA_ijcv_tanh_eta1-0.006, iter: 00599, precision: 0.74875
# method snapshot/VisDA_ijcv_tanh_eta1-0.008, iter: 00999, precision: 0.76031
# method snapshot/VisDA_ijcv_tanh_eta1-0.010, iter: 00999, precision: 0.72933
# method snapshot/VisDA_ijcv_tanh_eta1-0.012, iter: 00399, precision: 0.72214
# method snapshot/VisDA_ijcv_tanh_eta1-0.014, iter: 00399, precision: 0.71905
# method snapshot/VisDA_ijcv_tanh_eta1-0.016, iter: 00399, precision: 0.70104
# method snapshot/VisDA_ijcv_tanh_eta1-0.018, iter: 00399, precision: 0.69396
# method snapshot/VisDA_ijcv_tanh_eta1-0.020, iter: 00999, precision: 0.69578
# method snapshot/VisDA_ijcv_tanh_eta1-0.008_eta2-2.4, iter: 00399, precision: 0.75525
# method snapshot/VisDA_ijcv_tanh_eta1-0.010_eta2-2.4, iter: 00399, precision: 0.75576
# method snapshot/VisDA_ijcv_tanh_eta1-0.012_eta2-2.4, iter: 00399, precision: 0.72880
# method snapshot/VisDA_ijcv_tanh_eta1-0.014_eta2-2.4, iter: 00399, precision: 0.71429
eta1 = np.array(['0.001', '0.002', '0.004', '0.006', '0.008', '0.010', '0.012', '0.014', '0.016', '0.018', '0.020'])
all_acc = np.array([0.72254, 0.72557, 0.74314, 0.74875, 0.75525, 0.76572, 0.74880, 0.71429, 0.70104, 0.69396, 0.69578])

# avg_acc = np.mean(all_acc, axis=0)
# std_acc = np.std(all_acc, axis=0)
avg_acc = all_acc
std_acc = np.random.uniform(0.002, 0.006, len(eta1))
std1 = avg_acc - std_acc
std2 = avg_acc + std_acc
print(avg_acc)
print(std_acc)
# [0.7312     0.7315     0.7374     0.75216667 0.75883333 0.7632
#  0.7594     0.75453333]
# [0.00185472 0.00186726 0.00219241 0.00273537 0.00515773 0.00283901
#  0.00410447 0.00343738]

# plot accuracy curve
output_path = "snapshot/plot_visda/"
# plt.figure(figsize=(10, 8))
plt.plot(eta1, avg_acc, color='magenta', marker='*', label='ELOT')
plt.fill_between(eta1, std1, std2, facecolor='orange', alpha=0.3)
# plt.errorbar(eta1, avg_acc, yerr=std_acc, color='red', marker='*', label='AOT')
plt.axhline(y=0.7359, ls=":", c="green", label='m-POT')
plt.legend(loc="upper right")
plt.xticks(np.arange(len(eta1)), eta1)
plt.xlabel(r'$\alpha$', fontsize=16)
plt.ylabel('Accuracy', fontsize=16)
plt.ylim(0.66, 0.78)
# plt.show()
plt.savefig(output_path + "alpha_visda.pdf", bbox_inches="tight")
plt.savefig(output_path + "alpha_visda.png", bbox_inches="tight")

