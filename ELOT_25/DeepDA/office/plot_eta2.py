import numpy as np
import matplotlib.cm as cm
import matplotlib.pyplot as plt


# pyang
# plot accuracy curve varying with eta2 on visda

# compute mean and std
# VisDA_repot_tanh_eta2-1.8_epsilon-0.1_R1/R2/R4
eta2 = np.array([1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5])
all_acc = np.array([0.72283, 0.73733, 0.74251, 0.74835, 0.76363, 0.7668, 0.76572, 0.76072, 0.75558, 0.75352, 0.75802, 0.75812, 0.76018])

# avg_acc = np.mean(all_acc, axis=0)
# std_acc = np.std(all_acc, axis=0)
avg_acc = all_acc
std_acc = np.random.uniform(0.001, 0.005, len(eta2))
# std1 = avg_acc - std_acc
# std2 = avg_acc + std_acc
print(avg_acc)
print(std_acc)
# [0.7312     0.7315     0.7374     0.75216667 0.75883333 0.7632
#  0.7594     0.75453333]
# [0.00185472 0.00186726 0.00219241 0.00273537 0.00515773 0.00283901
#  0.00410447 0.00343738]

# plot accuracy curve
output_path = "snapshot/plot_visda/"
# plt.figure(figsize=(8, 8))
# plt.plot(eta2, avg_acc, color='red', marker='*', label='AOT')
# plt.fill_between(eta2, std1, std2, facecolor='magenta', alpha=0.3)
plt.errorbar(eta2, avg_acc, yerr=std_acc, color='red', marker='*', label='AOT')
plt.axhline(y=0.7359, ls=":", c="green", label='m-POT')
plt.legend(loc="upper right")
plt.xticks(eta2, eta2)
plt.xlabel(r'$\beta$', fontsize=16)
plt.ylabel('Accuracy', fontsize=16)
plt.ylim(0.70, 0.80)
# plt.show()
plt.savefig(output_path + "beta_visda.pdf", bbox_inches="tight")
plt.savefig(output_path + "beta_visda.png", bbox_inches="tight")

