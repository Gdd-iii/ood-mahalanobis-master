# Mahalanobis Regression Summary (Table 1 Format, DenseNet-100 / CIFAR-10)

> 实验设置：`--model densenet --in_data cifar10 --test_noise 0.01 --out_data all`。  
> 注：`Regression.py` 输出指标为 **TNR @ TPR95**（原论文 Table 1 为 `TNR @ 90% TPR`，且原论文使用 `ResNet-34`）；`Adversarial Attacks` 均值为 `fgsm, bim, deepfool, cwl2` 四项平均，`Out Datasets` 均值为 `svhn, imagenet_resize, lsun_resize` 三项平均。

## 1. 按原论文 Table 1 分组均值汇总

| In-Distribution | Training Distribution (`--train_data`) | Test Distribution | TNR @ TPR95 | AUROC |
| --- | --- | --- | --- | --- |
| CIFAR-10 | `fgsm` | Adversarial Attacks | **0.3951** | 0.7261 |
| CIFAR-10 | `fgsm` | Out Datasets | 0.3871 | 0.6334 |
| CIFAR-10 | `bim` | Adversarial Attacks | 0.2720 | 0.6901 |
| CIFAR-10 | `bim` | Out Datasets | 0.0726 | 0.3915 |
| CIFAR-10 | `deepfool` | Adversarial Attacks | 0.2804 | 0.7247 |
| CIFAR-10 | `deepfool` | Out Datasets | 0.1591 | 0.5435 |
| CIFAR-10 | `cwl2` | Adversarial Attacks | 0.2853 | **0.7304** |
| CIFAR-10 | `cwl2` | Out Datasets | 0.1607 | 0.5291 |
| CIFAR-10 | `imagenet_resize` (TinyImageNet) | Adversarial Attacks | 0.3512 | 0.7022 |
| CIFAR-10 | `imagenet_resize` (TinyImageNet) | Out Datasets | **0.3940** | **0.6691** |

## 2. 各测试集明细（TNR@TPR95 / AUROC）

| Training Set | `svhn` | `imagenet_resize` | `lsun_resize` | `fgsm` | `bim` | `deepfool` | `cwl2` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fgsm` | 0.0455 / 0.1282 | **0.6152** / 0.8950 | **0.5007** / 0.8769 | **0.8020** / **0.9629** | 0.4114 / 0.8075 | 0.1536 / 0.5501 | 0.2134 / 0.5840 |
| `bim` | 0.0058 / 0.0373 | 0.1459 / 0.5956 | 0.0662 / 0.5416 | 0.0567 / 0.6371 | **0.6234** / **0.8877** | 0.1730 / 0.5991 | 0.2348 / 0.6366 |
| `deepfool` | 0.0660 / **0.2425** | 0.2566 / 0.7161 | 0.1546 / 0.6718 | 0.0615 / 0.7779 | 0.5870 / 0.8564 | **0.2020** / **0.6136** | **0.2712** / **0.6508** |
| `cwl2` | 0.0412 / 0.1682 | 0.2747 / 0.7323 | 0.1661 / 0.6869 | 0.0775 / 0.7981 | 0.5918 / 0.8604 | **0.2020** / 0.6125 | 0.2699 / 0.6506 |
| `imagenet_resize` | **0.0808** / 0.2142 | 0.6049 / **0.9040** | 0.4964 / **0.8892** | 0.7634 / 0.9599 | 0.3085 / 0.7507 | 0.1372 / 0.5338 | 0.1954 / 0.5643 |
