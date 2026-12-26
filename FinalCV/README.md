# 对话问答回避检测与跨场景迁移分析

记者问有没有参加初选，受访者表示参加了，但拒绝透露投给谁。判断这一问的时候，“参加了”已经给出了答案。这个例子来自 QEvasion。实验考察同一段回答面对不同子问题时能否得到不同且正确的分类，随后用 QNLI 检查换到百科问答后需要多少标注。

## 复核已公布的数字

在本目录运行 `python verify_summary.py`，仅依赖 Python 标准库。脚本从三分类混淆矩阵计算每类指标，核对 570 份逐轮验证记录中的共同轮次和选型，重算 QNLI 各次抽样的平均值、标准差与配对差值。区间端点来自原始预测的 5000 次配对重抽，单凭汇总表无法重新生成端点。

| 研究问题 | 数据 |
|---|---|
| 如何选取超参数和复训轮次 | [训练设计](protocol.md)、[三折逐轮记录](summary/cv_history.csv)、[三折选择](summary/cv_scores.csv) |
| 合并各折未参与训练的预测后，结论是否一致 | [合并验证指标](summary/oof_scores.csv)、[组间差值](summary/oof_intervals.csv) |
| 能否识别明确不回答 | [测试成绩](summary/test_metrics.csv)、[混淆矩阵](summary/confusion.json)、[配对差值](summary/test_intervals.csv) |
| 同一个回答换个问题后结果如何 | [问题对、整组正确数](summary/test_metrics.csv)、[错误类型](summary/diagnostics.csv)、[训练集分组验证](summary/pair_scores.csv) |
| 阅读全文影响哪些问题 | [窗口与访谈来源](summary/by_window.csv)、[耗时和显存](summary/compute.csv)、[早期四十轮实验](summary/MN.csv) |
| 回答长度与采访来源的影响 | [按长度和匿名来源分组](summary/subsets.csv) |
| 迁移需要多少标注 | [逐次结果](summary/target_runs.csv)、[逐轮结果](summary/target_history.csv)、[学习曲线数据](summary/target_means.csv)、[差值区间](summary/target_intervals.csv) |

矩阵按行表示真实类别，按列表示预测类别。类别 0、1、2 分别为明确回答、模糊回答、明确不回答。表内比例使用 0 至 1 记数。strict、groups、pairs、false_split 分别是 11 条多数标注为拒答的命中数、37 组不同标签的全部正确数、56 对不同标签的同时正确数及 97 对相同标签被错误区分的数量。最后一项越小越好。

`qe_roberta` 是原实验的 RoBERTa-base。`L9` 取回答开头并同时学习九类策略。`Q40_MN` 来自单独保留验证集的历史实验，轮次由验证分数选出。`B3` 是使用回答开头 80 个 token 的 RoBERTa-large。新一轮先按验证结果选择 `FT_G`，由它完成迁移。全文窗口 `FT_W2` 在测试集上取得本轮最高 Macro-F1。两者单独训练、单独推理，测试集已经用于历次结果分析。

QNLI 表内 `qe` 为访谈模型继续更新全部编码层，`half` 冻结嵌入和前 12 层，`base` 从通用预训练模型出发。每个标注量共用同一批行号，统一报告第二轮结果。0 条表示直接迁移。当前模型和历史方法在各自的实验条件下独立评价。

## 实验结果

三折平均 Macro-F1 最高的是连续阅读前 240 个 token 的模型，第 9 轮为 64.18%。全文窗口模型第 10 轮为 63.76%。左图是训练损失，右图是验证集 Macro-F1。

![连续阅读与全文窗口的逐轮变化](summary/08_reading.png)

在 308 条访谈测试记录上，全文窗口模型的 Macro-F1 为 68.52%。与原实验相比，明确不回答由 11 条命中提高至 18 条，误报也从 10 条增加到 16 条。每一行的百分比之和约为 100%。

![原实验与全文窗口模型的混淆矩阵](summary/07_confusion.png)

仅用 1000 条 QNLI 标注，访谈后全参数微调的 Macro-F1 比直接使用通用预训练模型高 7.89 个百分点。标注量为 10% 时，前者低 1.03 个百分点。左图的误差线为十次抽样的样本标准差，右图的竖线为差值的 95% 配对区间。

![三种训练方式在不同标注量下的表现](summary/06_efficiency.png)

## 复现环境

使用 Linux、Python 3.10、支持 BF16 的 NVIDIA GPU。每次只指定一张可用显卡。脚本从公开数据重建分组、窗口和抽样，不依赖原机器的目录。需要重新训练时，从 Git 仓库根目录进入本目录，以下命令在同一个 Bash 会话中运行。

```bash
cd FinalCV
python3.10 -m venv .venv
source .venv/bin/activate
source env.sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
bash download.sh
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
python inputs_ft.py train
```

数据集版本见上级目录的 config.json。模型版本见 settings.py。下载脚本只取 RoBERTa-large 的 safetensors 权重。另取 DeBERTa 分词器复原早期比较时的长度排序。模型实际输入均由 RoBERTa 分词器生成。已有相同缓存时，可以在执行下载前将 HF_HUB_CACHE 设为已有的 Hugging Face Hub 目录。

## 训练和评价

按已发布的验证选择复训两个模型，评估访谈任务并复现五档目标标注量。

```bash
python reproduce.py fixed
python reproduce.py qe
python reproduce.py direct
python reproduce.py target
python intervals.py qe
python intervals.py qnli
```

完整重做验证选择时，在独立工作目录用 `python reproduce.py cv` 代替 `python reproduce.py fixed`。共 19 个配置，每个配置三折。历史训练复用了三个已经完成的对照折，公开程序可以从头运行这三个折。各训练按顺序执行，相同任务重新调用时保留已完成结果。选择后才能读取测试输入。只重训指定标注量时可以执行 `python reproduce.py target --arm half --budget 10474 --repeat 0`。结果保存在 `FineTune/results`，输入和预测保存在 `FineTune/work`，模型保存在 `FineTune/checkpoints`。全部重训需要预留数百 GB 空间。

## 历史实验

如需复现早期实验，准备环境时执行 `bash download.sh history`，该步骤额外准备 RoBERTa-base 和 MiniLM。完成 `python inputs_ft.py train` 后，在本目录运行以下命令。

```bash
mkdir -p .work
python history/windows.py qe_train qe_test
python history/opening.py L9
python history/split40.py
python history/dual.py MN
python history/short_inputs.py
python history/backbone.py full_B3
python history/backbone.py test_B3
python history/check.py
```

MiniLM 只用来选择早期双片段实验的输入位置。L9 在完整训练集训练五轮，原始记录使用 PyTorch 2.13.0 和 RTX 3090 Ti。MN 只用 2870 条记录训练，另 578 条决定轮次。短输入 B3 使用全部训练数据和恒定学习率。各自的计算环境、数据量、训练轮数和输入都可能影响结果。公开项目只包含源码、配置与汇总统计。完整访谈、逐条预测、模型参数和机器日志保留在实验环境中。

原实验的 RoBERTa 预测按照上级目录的说明生成，保存在上级目录的 results/roberta.npz。完成上述历史实验和新一轮访谈实验后，可用 `python intervals.py qe --history` 计算各组的配对区间。访谈按采访网址抽样，QNLI 按问题及抽样编号重抽。两项计算的结果均保存在 FineTune/results。
