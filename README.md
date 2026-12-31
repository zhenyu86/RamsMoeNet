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

准备两套本地初始化权重 `model_data/IRDST-H.pth` 和 `model_data/IRSTD-UAV.pth`。已有训练机可以继续使用各自的 `runs/<数据集>/v8-01/weights/best.pth`，代码会自动查找。每份权重对应一个数据集，请按名称保存。Git 仅同步代码、配置和实验报告。数据和运动图优先从项目内 `data/` 读取，其次从同级 `../data/` 读取。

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

在项目根目录执行下列命令。启动器自带 nohup，先训练和评测 IRDST-H，再独立训练和评测 IRSTD-UAV。每次训练默认 8 轮。

```bash
conda activate mpr
bash scripts/moe.sh start both moe-dp-01
```

每个训练进程自动识别全部可见 GPU，使用 PyTorch DataParallel。图像批量 `--batch_size` 和轨迹、专家批量 `--rank_batch` 都按每张卡计，默认各 128。完整批次的总量为每卡批量乘以可见卡数。两张卡每次更新合计 256，四张卡合计 512。末批按剩余样本数处理。轨迹图按显存预算分块计算，同一批次的梯度合并后更新一次。专家损失使用全批次的跨视频比较，训练器统一更新 EMA 和保存最佳权重。

只使用指定两张卡时，以下命令可直接指定卡号和每卡批量。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/moe.sh start both moe-dp-01 --batch_size 128 --rank_batch 128
```

`CUDA_VISIBLE_DEVICES=0` 会限制为单卡。旧命令 `start parallel` 用于同时启动两个独立单卡任务。单独训练一个数据集时，把 `both` 换成 `irdst-h` 或 `irstd-uav`，同样会使用全部可见卡。实验目录同名时请换一个实验名。

启动后查看 `train.log` 中的 `Visible GPUs`、`replicas` 和批量。两张卡应显示 `image batch=128 x 2 = 256`。每个实验的 `config.json` 和同步报告均记录可见卡数量、每卡批量和总批量。每个数据集只保存一份 `weights/best.pth`，支持换用不同数量的 GPU 评测。

### 5. 监控与对比

```bash
bash scripts/moe.sh status both moe-dp-01
tail -f runs/{IRDST-H,IRSTD-UAV}/moe-dp-01/train.log
```

出现 Finished 后，查看两份对比表。表内采用百分数，最后一列是相对 MPR-Net 论文的 AP50 差值，单位为百分点。

```bash
cat runs/IRDST-H/moe-dp-01/eval/test/comparison.csv
cat runs/IRSTD-UAV/moe-dp-01/eval/val/comparison.csv
```

重新评测当前架构的最佳模型可执行 `bash scripts/moe.sh eval both moe-dp-01`。更新前的实验报告保存在 `docs/results/`，用于对比。旧 MoE 检查点使用不同的专家输出维度，复核原实验时可在 Git 提交 `3a66561` 对应的代码上评测。

## 网络与复现条件

- 两个数据集共用同一架构和候选阈值，分别从本地 V8 权重初始化。先微调双尺度验证器和轨迹图，再缓存候选框、运动响应和历史路径。运动图可能使用后一帧，适用于离线检测。
- 外观、运动、轨迹专家对候选分数提供残差。原始分数、目标存在概率和两种候选来源的一致性共同控制调整幅度。三个专家的门控权重和为 1。
- 独立的定位分支在候选中心以一个输入像素为间隔采样 11×11 的局部对比度和配准后的时序残差。训练时随机镜像局部图块，预测偏移后映射回原图方向。中心位移每轴最多 1.5 像素，宽高在对数尺度修正。几何分支初始输出与输入框一致。
- 定位损失在初始 IoU 接近 0.50 和 0.75 时提高权重，并惩罚修正后 IoU 下降。质量头用修正框的实际 IoU 监督，其预测值参与排序。置信度阈值为 0.001，NMS 阈值为 0.65。
- 以验证集 AP50 选取 EMA 权重。相同时依次比较 AP75、分视频平均 AP50 和 AP。第 0 轮记录专家训练前的验证结果。IRDST-H 用 val 选权重、test 报告结果。IRSTD-UAV 的官方 val 同时用于选择和报告。历史测试表现参与过设计，本次训练只使用训练集标签更新参数。
- 用 `python scripts/summary.py` 查看模型参数量。训练参数、每轮损失、逐视频验证指标和专家使用情况分别见 `config.json`、`logs/epoch_loss.txt`、`logs/val_videos.csv`、`logs/expert_usage.csv`。

## 从训练机同步实验结果

在训练机的项目根目录执行以下命令。需要能通过 SSH 写入私有仓库。无需 GPU 或额外的 Python 库。

```bash
python scripts/sync_results.py moe-dp-01 --push
```

省略实验名时查找两个数据集下所有 MoE 实验。去掉 `--push` 可以只预览。请在训练结束或进程停止后执行。中断的实验会保留已有的有效指标。缺少正式评测时会提示，不能把训练中的最佳验证值当作测试结果。

同步工具在临时目录从私有仓库 main 分支重新检出，只提交 `docs/results/<数据集>/<实验名>/` 下的报告。它不使用训练机的暂存区和提交历史，不改动 runs。未配置 Git 提交身份时，报告提交使用 RamsMoeNet Reports 和 reports@localhost。重复同步相同内容不产生新提交。遇到同名实验的评测冲突会停止。

回到开发机的项目根目录执行 `git pull --ff-only origin main`。在 `training.json` 中查看训练参数、每轮损失、验证指标、分视频表现及专家使用情况。正式评测分别在 IRDST-H 的 `eval/test/` 和 IRSTD-UAV 的 `eval/val/`。评测文件包括指标、对比表、PR 曲线、专家统计和逐帧预测。逐帧预测只包含图像编号、类别编号、预测框和分数。数据集、原图、标注、权重、完整命令行和原始训练日志留在训练机。
