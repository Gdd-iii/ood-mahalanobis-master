### Side-by-Side OOD Detection Comparison

| Model / Run | OOD Dataset | Score Method | ID Acc | TNR@TPR95 | AUROC | Detection Acc | AUPR-In | AUPR-Out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adv_k_plus_1_fgsm_densenet_cifar10 | gaussian | energy | 92.64% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| adv_k_plus_1_fgsm_densenet_cifar10 | gaussian | msp | 92.64% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| adv_k_plus_1_fgsm_densenet_cifar10 | gaussian | one_minus_ood | 92.64% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| baseline_odin_densenet_cifar10 | gaussian | msp | 94.09% | 85.40% | 97.36% | 95.21% | 99.74% | 67.13% |
| baseline_odin_densenet_cifar10 | gaussian | odin | 94.09% | 100.00% | 99.77% | 99.52% | 99.98% | 92.74% |
| adv_k_plus_1_fgsm_densenet_cifar10 | lsun | energy | 92.64% | 66.14% | 94.29% | 87.42% | 94.95% | 93.51% |
| adv_k_plus_1_fgsm_densenet_cifar10 | lsun | msp | 92.64% | 46.03% | 92.08% | 86.29% | 93.65% | 89.84% |
| adv_k_plus_1_fgsm_densenet_cifar10 | lsun | one_minus_ood | 92.64% | 73.98% | 95.68% | 89.13% | 95.81% | 95.52% |
| baseline_odin_densenet_cifar10 | lsun | msp | 94.09% | 69.82% | 95.91% | 90.84% | 96.88% | 94.56% |
| baseline_odin_densenet_cifar10 | lsun | odin | 94.09% | 96.42% | 99.04% | 95.71% | 99.18% | 98.59% |
| adv_k_plus_1_fgsm_densenet_cifar10 | svhn | energy | 92.64% | 83.03% | 96.92% | 90.57% | 93.68% | 98.69% |
| adv_k_plus_1_fgsm_densenet_cifar10 | svhn | msp | 92.64% | 65.13% | 95.00% | 89.19% | 91.81% | 97.54% |
| adv_k_plus_1_fgsm_densenet_cifar10 | svhn | one_minus_ood | 92.64% | 80.98% | 96.03% | 89.78% | 89.90% | 98.38% |
| baseline_odin_densenet_cifar10 | svhn | msp | 94.09% | 32.95% | 87.81% | 81.08% | 81.28% | 92.92% |
| baseline_odin_densenet_cifar10 | svhn | odin | 94.09% | 30.65% | 83.04% | 75.25% | 71.80% | 91.11% |
| adv_k_plus_1_fgsm_densenet_cifar10 | tin | energy | 92.64% | 50.90% | 90.85% | 83.39% | 92.14% | 89.53% |
| adv_k_plus_1_fgsm_densenet_cifar10 | tin | msp | 92.64% | 35.35% | 88.95% | 82.59% | 91.15% | 86.01% |
| adv_k_plus_1_fgsm_densenet_cifar10 | tin | one_minus_ood | 92.64% | 59.45% | 92.98% | 86.25% | 93.13% | 92.54% |
| baseline_odin_densenet_cifar10 | tin | msp | 94.09% | 61.32% | 94.66% | 89.06% | 95.83% | 92.98% |
| baseline_odin_densenet_cifar10 | tin | odin | 94.09% | 92.41% | 98.33% | 94.04% | 98.48% | 97.91% |
| adv_k_plus_1_fgsm_densenet_cifar10 | uniform | energy | 92.64% | 100.00% | 100.00% | 99.98% | 100.00% | 100.00% |
| adv_k_plus_1_fgsm_densenet_cifar10 | uniform | msp | 92.64% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| adv_k_plus_1_fgsm_densenet_cifar10 | uniform | one_minus_ood | 92.64% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| baseline_odin_densenet_cifar10 | uniform | msp | 94.09% | 55.50% | 95.12% | 93.11% | 99.53% | 48.83% |
| baseline_odin_densenet_cifar10 | uniform | odin | 94.09% | 100.00% | 99.53% | 98.82% | 99.96% | 88.47% |
| adv_k_plus_1_fgsm_densenet_cifar10 | AVERAGE | energy | 92.64% | 80.01% | 96.41% | 92.27% | 96.15% | 96.34% |
| adv_k_plus_1_fgsm_densenet_cifar10 | AVERAGE | msp | 92.64% | 69.30% | 95.21% | 91.61% | 95.32% | 94.68% |
| adv_k_plus_1_fgsm_densenet_cifar10 | AVERAGE | one_minus_ood | 92.64% | 82.88% | 96.94% | 93.03% | 95.77% | 97.29% |
| baseline_odin_densenet_cifar10 | AVERAGE | msp | 94.09% | 61.00% | 94.17% | 89.86% | 94.65% | 79.28% |
| baseline_odin_densenet_cifar10 | AVERAGE | odin | 94.09% | 83.90% | 95.94% | 92.67% | 93.88% | 93.77% |
