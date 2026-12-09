# Muse 浏览器操作工程书：Kaggle 免费 GPU 训练第 4 个 OOD 模型

## 1. 任务目标与背景
在 Kaggle 上使用免费 GPU 运行本项目的第 4 个对抗训练模型：**`DenseNet-100 + CIFAR-10 + max_entropy + PGD-7`（从头训练 100 epochs）**。

所有代码（包含共享 BatchNorm 修复与每轮自动保存 / `--resume` 断点续训）已打包进一个**单文件自包含 Notebook**，运行时会自动下载 CIFAR-10 数据集，**无需上传本地 `data/`**。

- **待上传的本地 Notebook 文件绝对路径**：
  `/Users/kafuka/Documents/Course_assignment/Mechine_learning_and_AI/期末大作业/ood-mahalanobis-master/kaggle_run/kaggle_max_entropy_pgd.ipynb`
- **训练完成后的本地保存目录**：
  `/Users/kafuka/Documents/Course_assignment/Mechine_learning_and_AI/期末大作业/ood-mahalanobis-master/pre_trained_adv/`

---

## 2. 阶段 A：首次上传并提交后台运行（Save & Run All）

请严格按以下 UI 步骤操作：

1. **检查登录状态**：
   - 打开 `https://www.kaggle.com/code`，确认当前浏览器已登录用户的 Kaggle 账号。
   - 若未登录、需要手机短信/身份验证（注：Kaggle 开启 GPU 和 Internet 通常要求账号已完成 Phone Verification），或出现人机验证码（CAPTCHA），**立即停止并请用户手动在浏览器完成**，切勿尝试绕过。
2. **新建并导入 Notebook**：
   - 点击 **`+ New Notebook`**（或左侧菜单 **`Create` -> `New Notebook`**）。
   - 进入编辑器后，点击顶部菜单 **`File` -> `Import Notebook`**，选择上传本地文件：
     `/Users/kafuka/Documents/Course_assignment/Mechine_learning_and_AI/期末大作业/ood-mahalanobis-master/kaggle_run/kaggle_max_entropy_pgd.ipynb`
3. **重命名 Notebook**：
   - 将左上角标题修改为：`ood-densenet-cifar10-max-entropy-pgd`
4. **配置右侧 Notebook Settings（必须逐项确认）**：
   - 展开右侧边栏 **`Notebook options`**（或点击右上角设置图标）：
     - **Accelerator**：优先选择 **`GPU P100`**（单卡 FP32 最快，最适合单卡训练；若 `GPU P100` 不可用或配额不足，备选 **`GPU T4 x2`**）。
     - **Internet**：切换为 **`ON`**（下载 CIFAR-10 必需）。
     - **Persistence**：若有该选项，选择 **`Files only`**。
   - **禁止修改任何代码单元中的训练超参数**（必须严格保持 `--epochs 100 --batch_size 128 --lr 0.1 --adv_steps 7 --eps 0.03137 --lambda_ood 0.5 --seed 0`）。
5. **提交后台 Commit 运行（不要仅用交互式 Run All）**：
   - 点击右上角 **`Save Version`**；
   - Version Type 选择 **`Save & Run All (Commit)`**；
   - Version Name 填写：`v1-train`；
   - 点击 **`Save`** 提交后台运行（Commit 模式即使关闭网页也会在云端持续运行，单次最长约 12 小时）。
6. **验证启动成功再汇报**：
   - 点击左下/右下角出现的版本运行事件（**View Active Events** -> 点击 `v1-train` 查看实时日志）；
   - 等待约 1–2 分钟，确认日志依次出现以下关键输出：
     1. Cell 2 输出 `Extracted files verified: 8` 且 **`CUDA available: True`**（GPU 为 P100 或 T4）；
     2. Cell 3 输出 `Starting fresh training from Epoch 1/100`；
     3. CIFAR-10 开始下载或加载成功，并打印 `Config: dataset=cifar10 (K=10) | net=densenet | mode=max_entropy | attack=pgd (eps=0.0314, steps=7) ... epochs=100`。
   - 确认以上启动信号后即可向用户汇报“已提交 Kaggle Commit 并成功开跑”（**不要取消或停止运行中的任务**）。

---

## 3. 阶段 B：若遇 12 小时超时中断，如何无缝断点续跑

Notebook 已内置断点续训逻辑（每轮结束自动保存 `*_last.pth` 与 `*_best.pth`）。如果 `v1-train` 跑满 12 小时被 Kaggle 强制停止、且尚未达到 Epoch 100，按以下步骤继续跑完剩余轮次：

1. 打开该 Notebook 页面（`ood-densenet-cifar10-max-entropy-pgd`），点击 **`Edit`** 进入编辑界面。
2. 在右侧边栏 **`Input`** 区域点击 **`+ Add Input`** -> 选择 **`Your Work`** -> 找到并添加**本 Notebook 自己上一个版本的 Output（即 `ood-densenet-cifar10-max-entropy-pgd` 的输出）**。
3. 再次确认右侧设置：
   - **Accelerator**：**`GPU P100`**（或 **`GPU T4 x2`**）
   - **Internet**：**`ON`**
4. **不要修改任何代码**：Cell 3 会自动扫描 `/kaggle/input` 下 `epoch` 最大的 `densenet_cifar10_max_entropy_pgd_last.pth` 和 `densenet_cifar10_max_entropy_pgd_best.pth`，把历史最优权重复制到 `/kaggle/working/pre_trained_adv/` 并自动拼接 `--resume` 从中断的下一轮继续跑到 Epoch 100。
5. 点击 **`Save Version`** -> **`Save & Run All (Commit)`**，Version Name 填写 `v2-resume` 提交。
6. 在日志中确认打印了 `Copied previous best checkpoint ...` 和 `Resuming training from ... (completed epoch=XX)` 即表示续跑成功。

---

## 4. 阶段 C：训练完成（Epoch 100）后的产物下载

当最新运行版本的任务状态变为 **Succeeded / Complete** 后：

1. 进入该版本的 **`Output`**（输出文件）面板，确认日志中 Cell 4 输出 `densenet_cifar10_max_entropy_pgd_last.pth` 的 `epoch=100`。
2. 下载以下文件到本地：
   - 必下文件：**`pre_trained_adv/densenet_cifar10_max_entropy_pgd_best.pth`**（约 6.6 MB），保存到本地：
     `/Users/kafuka/Documents/Course_assignment/Mechine_learning_and_AI/期末大作业/ood-mahalanobis-master/pre_trained_adv/densenet_cifar10_max_entropy_pgd_best.pth`
   - 建议留档文件：**`train_max_entropy_pgd.log`**（完整训练日志），可放到本地 `kaggle_run/` 或 `output/` 目录下。
   - （如果浏览器是整包下载 Output zip，请解压并把上述 `.pth` 放进指定 `pre_trained_adv/` 目录。）
3. 完成后通知用户，后续由本地助手运行 `eval_adv_ood.py` 生成最终 4 模型 + Baseline/ODIN 的完整对比报告。

---

## 5. 操作约束与安全边界
- **严禁改动超参数**：不要修改学习率、batch size、PGD 步数、随机种子或网络结构。
- **严禁绕过验证**：遇到登录、手机绑定验证、人机验证（CAPTCHA）或 GPU 配额限制时，立即停止并提示用户接管浏览器处理。
- **严禁误停任务**：确认 `Save & Run All (Commit)` 启动后不要点 Cancel / Stop。
