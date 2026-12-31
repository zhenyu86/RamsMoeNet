# RamsMoeNet · MixtureRAMS

在同一套检测和时序网络中，由门控网络逐个候选框融合外观、运动和轨迹三个专家的预测。IRDST-H 与 IRSTD-UAV 分别训练。两个实验共用结构、训练流程和检测阈值，门控没有数据集名称或视频编号输入。

## 换机器训练

适用于 Linux、Bash、Conda 和 NVIDIA GPU。以下示例把新项目放在 `~/infrared_recognition`，可以换成自己的目录。建议先用空目录，避免覆盖已有实验。

### 1. 解压或克隆

**拿到完整压缩包时只需解压一次。** 在存放压缩包的目录打开终端，确保当前目录下没有同名项目。

```bash
tar -xzf RamsMoeNet.tar.gz
cd RamsMoeNet
```

完整包已包含两套数据及运动图、模型权重、历史实验、Git 记录和环境说明。无需再克隆或配置 SSH 就可以训练。已有 mpr 环境时直接运行以下命令。新建环境请看第 2 节。下文的示例路径可替换成实际解压位置。

```bash
conda activate mpr
python scripts/verify_data.py
bash scripts/moe.sh start both moe-01 --batch_size 8 --rank_batch 32 --epochs 8 --num_workers 4
```

**只通过 GitHub 获取代码或后续同步时**，先为本机配置 SSH。

每台机器单独配置一次。已有 `~/.ssh/id_ed25519.pub` 就直接执行第二条命令，避免覆盖原密钥。

```bash
ssh-keygen -t ed25519
cat ~/.ssh/id_ed25519.pub
```

将打印出的公钥整行添加到 [GitHub 仓库的 Deploy keys](https://github.com/zhenyu86/RamsMoeNet/settings/keys)。开发机勾选 Allow write access，训练机只读即可。私钥始终留在生成它的机器上。

训练机首次克隆时执行以下命令。

```bash
mkdir -p ~/infrared_recognition
cd ~/infrared_recognition
git clone git@github.com:zhenyu86/RamsMoeNet.git
```

后续在训练机的 `RamsMoeNet` 目录运行 `git pull --ff-only origin main`。开发机在提交修改后运行 `git push -u origin main`。

本仓库根目录直接包含 `run_moe.py`、`nets/` 和 `scripts/`。Git 仅包含代码、配置和文档。首次克隆后，从完整压缩包复制 data/ 和两套 runs/数据集名/v8-01/weights/best.pth 到相同位置。所有训练和评测入口优先读取项目内的 `data/`，没有该目录时使用项目同级的 `../data/`。MPR-Net 官方权重复测指标优先从同级 MPR-Net/results 读取，缺失时使用 `docs/benchmarks/` 的副本。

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

先确认 GPU 可用，再核对数据和 V8 文件。最后一条命令只读取权重并用合成输入检查网络，不训练真实数据。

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

### 4. 复制训练命令

选择以下一种启动方式。同名实验不会被覆盖，重跑时把示例中的 moe-01 改成 moe-02 等新名称。启动器调用当前环境的 Python，也支持用 RAMS_PYTHON 指定解释器绝对路径。脚本自带 nohup。

**推荐一次启动两个数据集**，先完成 IRDST-H，再独立训练 IRSTD-UAV，训练后各自自动评测。两个数据集的权重和日志分开保存。

```bash
conda activate mpr
cd ~/infrared_recognition/RamsMoeNet
bash scripts/moe.sh start both moe-01 --batch_size 8 --rank_batch 32 --epochs 8 --num_workers 4
```

只启动 IRDST-H 时使用以下命令。

```bash
bash scripts/moe.sh start irdst-h moe-01 --batch_size 8 --rank_batch 32 --epochs 8 --num_workers 4
```

只启动 IRSTD-UAV 时使用以下命令。

```bash
bash scripts/moe.sh start irstd-uav moe-01 --batch_size 8 --rank_batch 32 --epochs 8 --num_workers 4
```

`--batch_size` 控制图像批量，示例设为 8，省略时默认 6。`--rank_batch` 控制轨迹和专家阶段每批帧数。显存紧张时可以改用 `--batch_size 4 --rank_batch 16`，共享内存受限时可以使用 `--num_workers 0`。

### 5. 查看状态和对比结果

```bash
bash scripts/moe.sh status both moe-01
tail -f runs/{IRDST-H,IRSTD-UAV}/moe-01/train.log
```

Ctrl+C 可退出 tail。日志中 Queued 表示等待，Finished 表示该组训练和评测均已完成。对比表使用百分数，差值使用百分点。

```bash
cat runs/IRDST-H/moe-01/eval/test/comparison.csv
cat runs/IRSTD-UAV/moe-01/eval/val/comparison.csv
```

只在需要重新评测时执行 `bash scripts/moe.sh eval both moe-01`，会更新相应评测文件。

## 复现条件

- 分别从 `runs/<数据集>/v8-01/weights/best.pth` 导入同一数据集的已有参数。保留两份 V8 源文件及各自的 config.json。新实验权重完整保存，后续评测可以独立加载。
- 旧检查点的结构有差异。新模型总是实例化双尺度时序验证器和轨迹评分网络，忽略旧版的 policy。UAV 缺少的验证器使用新参数初始化。两边都训练验证器及轨迹评分层。两次实验的完整初始权重不同，属于各自数据集的预训练后微调。与 [UnifiedRAMS](docs/Unified.md) 的同初始化实验有区别。
- 双数据集启动会核对网络结构指纹、专家和门控的初始权重指纹、参数量、随机种子、批量、轮次和学习率。两边分别使用 512×512 与 512×640 输入。共用四帧图像和预计算运动图。运动图可能使用后一帧，不宜宣传为严格在线推理。
- IRDST-H 使用 val 选权重、test 报告最终结果。IRSTD-UAV 的官方 val 同时用于选权重和报告结果。历史测试表现参与过方法设计，训练只使用训练集标签，选权重只使用验证集标签。

## 训练方法

1. 复用双尺度检测器、水平翻转候选、四帧局部验证和独立运动搜索。先用训练集分别微调时序验证器和轨迹评分层，每组一次遍历，保留更新量的 15%。冻结其余已有参数。
2. 缓存候选框和局部图块，按 1、2、4、8、16 帧间隔关联历史目标。视频切换或帧号中断时重新开始。即使主检测器没有候选，运动峰值也可以参加后续复核。
3. 三个专家都执行。外观专家读取局部对比度和检测分数，运动专家读取配准残差、运动先验及定位质量，轨迹专家用 GRU 编码历史支持。门控根据各路证据的一致性、场景竞争程度和历史有效性分配权重，融合置信度和位置修正。分数阈值 0.001，NMS 阈值 0.65。
4. 训练时扰动部分候选分数，强化对高分背景与弱目标的辨别。损失覆盖帧内和跨视频排序、框质量、专家独立预测、门控和负载均衡。默认 8 轮，图像批量 6、候选训练每批 32 帧、初始学习率 0.0003。全模型 7,158,525 个参数，其中混合专家和门控共 19,298 个参数。
5. 按验证集整体 AP50 的 90% 加各视频 AP50 平均值的 10% 选择 EMA 权重。第 0 轮记录完成时序微调、尚未加入专家修正的表现，只作为对照。最佳轮次仅从训练后的专家模型中选出。

## 实验记录

每组结果位于 `runs/<数据集>/moe-01/`。

| 文件 | 内容 |
|---|---|
| config.json、summary.json | 源权重、结构及初始化指纹、训练设置、最佳轮次与专家训练前的 AP50 |
| logs/val_ap.csv、logs/val_videos.csv | 每轮整体和分视频验证指标，按 0 至 1 存储 |
| logs/expert_usage.csv | 验证集全部有效候选及 NMS 保留框的平均门控权重 |
| weights/best.pth、weights/last.pth | 最佳和最后一轮完整推理权重 |
| eval/划分/comparison.csv | MPR-Net 论文与官方权重复测、已有 V7、V8、Unified 和本次结果 |
| eval/划分/expert_usage.json、experts_by_video.csv | 专家平均权重与分视频权重。无保留框时，分视频均值留空 |

门控均值只能说明模型如何分配权重。要判断专家是否提高精度，请同时查看第 0 轮与训练后的验证记录。此前的 [V7](docs/V7.md)、[V8](docs/V8.md) 和 [Unified](docs/Unified.md) 仍可单独查看。可用 `python -m scripts.check_moe` 执行合成输入检查。

## 从训练机同步实验结果

在训练机的项目根目录执行以下命令。需要能通过 SSH 写入私有仓库。无需 GPU 或额外的 Python 库。

```bash
python scripts/sync_results.py --push
```

默认查找两个数据集下所有 MoE 实验。只同步指定实验时使用 `python scripts/sync_results.py moe-03 --push`，去掉 `--push` 可以只预览。请在训练结束或进程停止后执行。中断的实验会保留已有的有效指标。缺少正式评测时会提示，不能把训练中的最佳验证值当作测试结果。

同步工具在临时目录从私有仓库 main 分支重新检出，只提交 `docs/results/<数据集>/<实验名>/` 下的报告。它不使用训练机的暂存区和提交历史，不改动 runs。未配置 Git 提交身份时，报告提交使用 RamsMoeNet Reports 和 reports@localhost。重复同步相同内容不产生新提交。遇到同名实验的评测冲突会停止。

回到开发机的项目根目录执行 `git pull --ff-only origin main`。在 `training.json` 中查看训练参数、每轮损失、验证指标、分视频表现及专家使用情况。正式评测分别在 IRDST-H 的 `eval/test/` 和 IRSTD-UAV 的 `eval/val/`。评测文件包括指标、对比表、PR 曲线、专家统计和逐帧预测。逐帧预测只包含图像编号、类别编号、预测框和分数。数据集、原图、标注、权重、完整命令行和原始训练日志留在训练机。
