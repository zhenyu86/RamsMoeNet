# RamsMoeNet · MixtureRAMS

在同一套检测和时序网络中，由门控网络逐个候选框融合外观、运动和轨迹三个专家的预测。IRDST-H 与 IRSTD-UAV 分别训练。两个实验共用结构、训练流程和检测阈值，门控没有数据集名称或视频编号输入。

## 换机器训练

适用于 Linux、Bash、Conda 和 NVIDIA GPU。以下示例把新项目放在 `~/infrared_recognition`，可以换成自己的目录。建议先用空目录，避免覆盖已有实验。

### 1. 更新代码或首次克隆

已有项目时在项目根目录执行 `git pull --ff-only origin main`。首次使用时先给训练机配置 SSH，若需上传报告，请给该机器仓库写权限。

```bash
mkdir -p ~/infrared_recognition
cd ~/infrared_recognition
git clone git@github.com:zhenyu86/RamsMoeNet.git
cd RamsMoeNet
```

克隆后，训练直接读取 `model_data/IRDST-H.pth` 和 `model_data/IRSTD-UAV.pth`。训练机完成论文归档后，正式权重随 Git 放在 `docs/results/<数据集>/RamsMoeNet/weights/best.pth`。使用 `python scripts/check_weights.py` 核对四个权重，`bash scripts/moe.sh eval both RamsMoeNet` 可以直接评测。新训练请另取实验名，例如 `bash scripts/moe.sh start both repro-01`。

数据集统一放在仓库上一级，父目录结构如下。多个算法可以共用这份数据。

```text
infrared_recognition/
├── RamsMoeNet/
└── data/
    ├── IRDST-H/
    ├── IRSTD-UAV/
    ├── motion_difference_map_IRDST-H/
    └── motion_difference_map_IRSTD-UAV/
```

### 2. 创建环境

新机器已有可用的 GPU 版 torch 和 torchvision 时，激活对应环境并直接安装 requirements.txt。新建环境可按以下示例操作。示例选择 CUDA 12.6 的 PyTorch 安装源，实际选择应与新机器的驱动和 GPU 相适配。若需要其他版本，在安装项目依赖前按 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 安装匹配的 torch 和 torchvision。

```bash
cd ~/infrared_recognition/RamsMoeNet
nvidia-smi
conda create -n mpr python=3.12 -y
conda activate mpr
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
```

原机器的 Python 和包版本记录在 [docs/mpr-versions.txt](docs/mpr-versions.txt)，用于排查环境差异。这里的 requirements.txt 采用版本范围，安装结果可能与原机器不同。

### 3. 启动前检查

先确认 GPU 可用，再核对数据和初始化权重。最后一条命令只读取权重并用合成输入检查网络，不训练真实数据。

```bash
cd ~/infrared_recognition/RamsMoeNet
conda activate mpr
python - <<'PY'
import sys, torch, torchvision, cv2, torch_dct, pycocotools
print(sys.executable, torch.__version__, torchvision.__version__, torch.version.cuda)
assert torch.cuda.is_available(), "GPU unavailable. Check NVIDIA driver and PyTorch installation."
print(torch.cuda.get_device_name(0))
PY
python scripts/verify_data.py
python -m scripts.check_moe
```

本机数据检查为 IRDST-H 16,773 帧、IRSTD-UAV 15,106 帧，缺少运动图均为 0。若数量不符，请先核对文件目录和复制结果。

### 4. 训练和评测

每个数据集独立训练 8 轮，按上一版实验默认使用 IRDST-H 图像批量 256、IRSTD-UAV 图像批量 128，轨迹与专家批量均为 32。传入 `--batch_size 128` 可以统一图像批量。训练结束自动评测，`start` 自带 nohup。重跑请换一个实验名。

默认使用第一张可见 GPU，先训练和评测 IRDST-H，再训练和评测 IRSTD-UAV。指定 GPU 0 的命令如下。

```bash
conda activate mpr
CUDA_VISIBLE_DEVICES=0 bash scripts/moe.sh start both RamsMoeNet
```

旧命令中的 `parallel` 也按 `both` 顺序执行。

单独启动可将 `both` 换成 `irdst-h` 或 `irstd-uav`。两组实验各自写入 `runs/<数据集>/RamsMoeNet/`，仅保留验证选中的 `weights/best.pth`。原有实验目录会触发同名保护。

### 5. 监控与对比

```bash
bash scripts/moe.sh status both RamsMoeNet
tail -f runs/{IRDST-H,IRSTD-UAV}/RamsMoeNet/train.log
```

出现 Finished 后，查看两份对比表。表内采用百分数，最后一列是相对 MPR-Net 论文的 AP50 差值，单位为百分点。

```bash
cat runs/IRDST-H/RamsMoeNet/eval/test/comparison.csv
cat runs/IRSTD-UAV/RamsMoeNet/eval/val/comparison.csv
```

重新评测当前架构的最佳模型可执行 `bash scripts/moe.sh eval both RamsMoeNet`。正式报告统一放在 `docs/results/<数据集>/RamsMoeNet/`，历史实验名记录在归档清单中。

## 训练机归档论文结果

停止训练进程，激活 mpr，在项目根目录执行以下命令。

```bash
python scripts/archive_paper.py
```

工具核对两套实验的初始化指纹、训练曲线、最佳轮次、指标和预测，预览待清理目录。输入 ARCHIVE 后使用隔离的 Git 工作区提交两套 best.pth、配置、指标和评测文件。重新克隆远端并逐文件校验 SHA-256 后才更名、清理。同步后的其他机器在项目根目录执行 `python scripts/archive_paper.py --restore` 恢复到 runs。归档保留原始配置中的历史路径，评测使用当前目录。

清理范围为两套数据下识别出的旧实验目录，包括其中的日志与权重。原版过程日志保留在训练机，两份初始化权重随仓库同步。旧实验代码与报告仍可由 Git 历史追溯。GitHub 私有仓库存放两套正式权重和数值报告，独立的原始数据集约 41 GiB，须在本地保留。

## 网络与复现条件

- 两个数据集共用同一架构和候选阈值，分别从本地 V8 权重初始化。训练参数为 8 轮、学习率 0.0003、种子 2023、2 个加载进程。运动图可能使用后一帧，适用于离线检测。
- 外观、运动、轨迹三个专家各自预测分数、中心和尺寸残差。路由器逐候选加权融合，中心单轴偏移上限为 0.8 像素。
- 以验证集全局 AP50 的 90% 和分视频平均 AP50 的 10% 选取 EMA 权重。第 0 轮仅作诊断。IRDST-H 用 val 选权重、test 报告结果。IRSTD-UAV 官方 val 同时用于选择和报告。历史测试表现参与过设计。
- 用 `python scripts/summary.py` 查看模型参数量。训练参数、每轮损失、逐视频验证指标和专家使用情况分别见 `config.json`、`logs/epoch_loss.txt`、`logs/val_videos.csv`、`logs/expert_usage.csv`。

## 从训练机同步实验结果

在训练机的项目根目录执行以下命令。需要能通过 SSH 写入私有仓库。无需 GPU 或额外的 Python 库。

```bash
python scripts/sync_results.py --push
```

省略实验名时查找两个数据集下所有 MoE 实验。去掉 `--push` 可以只预览。请在训练结束或进程停止后执行。中断的实验会保留已有的有效指标。缺少正式评测时会提示，不能把训练中的最佳验证值当作测试结果。

同步工具在临时目录从私有仓库 main 分支重新检出，只提交 `docs/results/<数据集>/<实验名>/` 下的报告。它不使用训练机的暂存区和提交历史，不改动 runs。未配置 Git 提交身份时，报告提交使用 RamsMoeNet Reports 和 reports@localhost。重复同步相同内容不产生新提交。遇到同名实验的评测冲突会停止。

回到开发机的项目根目录执行 `git pull --ff-only origin main`。在 `training.json` 中查看训练参数、每轮损失、验证指标、分视频表现及专家使用情况。正式评测分别在 IRDST-H 的 `eval/test/` 和 IRSTD-UAV 的 `eval/val/`。评测文件包括指标、对比表、PR 曲线、专家统计和逐帧预测。逐帧预测只包含图像编号、类别编号、预测框和分数。数据集、原图、标注、权重、完整命令行和原始训练日志留在训练机。
