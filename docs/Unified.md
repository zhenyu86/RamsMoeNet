# RAMS-Net · UnifiedRAMS

IRDST-H 和 IRSTD-UAV 共用 `nets/rams.py` 中的 `UnifiedRAMS()`。模型构造、前向、损失、候选复核、框修正和后处理均不接收数据集名称。两次训练各自从同一初始状态开始，分别保存学到的参数。

## 一次启动两个实验

```bash
conda activate mpr
cd ~/infrared_recognition/RamsMoeNet
bash scripts/unified.sh start both unified-01
```

脚本自带 nohup。先训练 IRDST-H 并用验证集选出的最佳权重评测 test，再从头训练 IRSTD-UAV 并评测官方 val。后者没有独立测试集，选权重和报告结果共用验证集。两次训练串行使用同一设备。任一步失败会停止，已经存在的实验目录会阻止同名启动。

```bash
bash scripts/unified.sh status both unified-01
tail -f runs/{IRDST-H,IRSTD-UAV}/unified-01/train.log
cat runs/IRDST-H/unified-01/eval/test/comparison.csv
cat runs/IRSTD-UAV/unified-01/eval/val/comparison.csv
```

两个日志各出现 `Finished` 表示各自的评测也已结束。Ctrl+C 可退出 tail。显存紧张时可为两个数据集一起调小批量，例如 `bash scripts/unified.sh start both unified-02 --batch_size 3`。多进程数据加载受限时可追加 `--num_workers 0`。单独启动时将 both 替换为 irdst-h 或 irstd-uav。仅双数据集启动时自动交叉核对配置。

重做验证或最终评测时使用已保存的最佳权重，输出会更新相应的评测目录。

```bash
bash scripts/unified.sh val irdst-h unified-01
bash scripts/unified.sh eval both unified-01
```

## 结构和训练

- 主干从本地 `model_data/pretrained/yolox_s/pre_trained_backbone.pth` 严格加载 stem 至 dark4。当前帧的步长 4、8、16 特征自顶向下融合，保留小目标的定位细节。
- 沿用 v8 的四帧配准、局部背景运动补偿和全图搜索。通道门控根据局部外观和运动特征融合两路信息。联合热图和运动热图各有中心与框监督，分别提供最多 16 和 8 个候选。
- 两组候选共用复核器。按时间顺序编码三张配准残差局部图，结合候选中心的融合特征，训练时对高分误报施加排序损失。17×17 局部采样分支预测框修正、目标存在性和修正前后质量。修正强度由质量增益和目标存在概率决定。全程共用 0.001 分数阈值和 0.65 NMS 阈值。
- 两个数据集的输入均为四帧。IRDST-H 使用 512×512，IRSTD-UAV 使用 512×640。适配器保留各自的文件命名、填充值和划分边界。预计算运动图可能包含后一帧信息，不能据此声称严格在线推理。UAV 训练时屏蔽跨划分的历史帧和运动图。
- 1,608,854 个参数全部参与训练。默认随机种子 2023，24 轮，批量 6，AdamW 主学习率 0.0005，预训练编码器学习率为其 20%。按视频帧数的平方根倒数采样，预热后余弦衰减。按 EMA 模型的验证 AP50 选权重，同分依次比较 AP75、AP。GPU 默认 4 个数据加载进程，CPU 默认单进程。

## 核对实验

每个实验保存在 `runs/<数据集>/<实验名>/`。第二次训练在写入权重前核对第一次的网络结构、初始张量、随机种子、轮次、批量、学习率和数据加载进程数。

| 文件 | 用途 |
|---|---|
| config.json | settings.model 下的 architecture、initial_weights 和 parameters 可逐项核对 |
| train.log、train.pid | 训练及自动评测日志、串行任务进程号 |
| logs/epoch_loss.txt、logs/val_ap.csv | 每轮损失与验证指标，AP 使用 0 到 1 的比例 |
| summary.json | 最佳轮次与选权重指标 |
| weights/best.pth、weights/last.pth | 仅保存最佳及最后一轮的 EMA 推理权重，不含优化器状态 |
| eval/划分/metrics.txt、comparison.csv | 本次指标及与 MPR-Net、已有 v7、v8 的对比，CSV 使用百分数 |

用 `python -m scripts.check_unified` 在 CPU 上验证两种输入尺寸的执行顺序、初始化、梯度和权重重载。用 `python scripts/summary.py --input_shape 512 640` 可查看参数量及 THOP 对支持算子的 MAC 估计。

## 历史实验

v7-01 和 v8-01 的原始实验保留在 runs 中。它们使用各自检查点内嵌的历史参考层，两个数据集之间存在结构差异。兼容代码位于 `nets/archive_reference.py`，其中部分模块也用于 [v7](V7.md)、[v8](V8.md) 和新的混合专家模型。UnifiedRAMS 无需加载任何历史 RAMS 权重。历史指标只供对比，统一方法的结果以新实验生成的文件为准。
