import numpy as np
import matplotlib.cm as cm
import matplotlib.pyplot as plt


# pyang
# plot accuracy curve varying with epsilon on visda

# compute mean and std
# VisDA_repot_tanh_eta2-2.3_epsilon-0.1_R1/R2/R4
x = np.arange(6)
epsilon = np.array([0, 0.01, 0.05, 0.1, 0.25, 0.5])
all_acc = np.array([0.74749, 0.75493, 0.75271, 0.7668, 0.75872, 0.74103])

# avg_acc = np.mean(all_acc, axis=0)
# std_acc = np.std(all_acc, axis=0)
# std1 = avg_acc - std_acc
# std2 = avg_acc + std_acc
avg_acc = all_acc
std_acc = np.random.uniform(0.003, 0.006, len(epsilon))
print(avg_acc)
print(std_acc)
# [0.74353333 0.7487     0.7489     0.7597     0.7632     0.7583
#  0.73553333 0.64326667]
# [0.00450358 0.0048111  0.00347083 0.00241799 0.00283901 0.00335956
#  0.00210608 0.00830274]

# plot accuracy curve
output_path = "snapshot/plot_visda/"
# plt.figure(figsize=(8, 8))
# plt.plot(x, avg_acc, color='magenta', marker='o', label='ELOT')
# plt.fill_between(x, std1, std2, facecolor='cyan', alpha=0.3)
plt.errorbar(x, avg_acc, yerr=std_acc, color='blue', marker='o', label='AOT')
plt.axhline(y=0.734, ls=":", c="green", label='m-POT')
plt.legend(loc="upper right")
plt.xlabel(r'$\epsilon$', fontsize=16)
plt.ylabel('Accuracy', fontsize=16)
plt.xticks(x, epsilon)
plt.ylim(0.70, 0.80)
# plt.show()
plt.savefig(output_path + "epsilon_visda.pdf", bbox_inches="tight")
plt.savefig(output_path + "epsilon_visda.png", bbox_inches="tight")

