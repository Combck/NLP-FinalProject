# 对话问答回避检测与跨场景迁移分析

[期末实验代码、复现命令和汇总数据](FinalCV/README.md)

同一段采访回答，可能直接回答了第一问，又回避了第二问。期末实验用 QEvasion 检查模型能否分辨同一回答下的不同子问题，在 QNLI 上研究更换场景后需要多少标注。所有候选模型独立训练和评价。

进入 `FinalCV` 目录执行 `python verify_summary.py`，可用标准库核对三分类指标、三折选择和跨场景迁移均值。该目录中同时保留了表现下降的实验和配对差值区间。

| 期末报告 | 对应记录 |
|---|---|
| 表4 至表6、图3，访谈分类和拒答 | [三类成绩与子问题计数](FinalCV/summary/test_metrics.csv)、[混淆矩阵](FinalCV/summary/confusion.json)、[差值区间](FinalCV/summary/test_intervals.csv) |
| 图4、图5，损失与验证成绩 | [双片段四十轮](FinalCV/summary/MN.csv)、[三折逐轮记录](FinalCV/summary/cv_history.csv)、[轮次选择](FinalCV/summary/cv_scores.csv) |
| 表8，阅读范围变化 | [相同输入、延长回答和多个窗口的比较](FinalCV/summary/by_window.csv) |
| 表10、表11、图6，迁移和标注量 | [每次取样](FinalCV/summary/target_runs.csv)、[均值和标准差](FinalCV/summary/target_means.csv)、[差值区间](FinalCV/summary/target_intervals.csv) |

四组改进在汇总表中依次记为 `L9`（开头与策略）、`Q40_MN`（双片段）、`FT_G`（连续阅读）和 `FT_W2`（全文窗口）。由三折验证选出连续阅读模型进行 QNLI 迁移。原始问答、逐条预测和模型权重均未上传。

## 早期实验中的 QNLI 取样方式

在 QNLI 上标注 10474 条记录时，每题取一句可以覆盖 10474 个问题，每题取两句可以覆盖 5237 个问题。固定 MiniLM 表示和逻辑回归训练方法，十次配对抽样中每题两句的 Macro-F1 都较高。平均提高 0.566 个百分点，按问题和抽样轮次重抽样得到的 95% 区间为 0.332 至 0.810 个百分点。同一问题下两句排序的差值区间包含 0。

![不同标注量下的学习曲线](results/figures/curve.png)

![等预算条件下的配对差异](results/figures/paired.png)

## 复核早期取样实验和原始基线

从仓库根目录运行 `python verify_public.py`。该脚本仅使用 Python 标准库，从混淆矩阵计算分类指标，核对逐次训练的均值、标准差、抽样编号和配对差值。重新计算 5000 次重抽样区间需要按下文生成逐条预测。

| 早期实验 | 结果文件 | 计算方式 |
|---|---|---|
| 类别分布 | [回答类别](results/labels.png)、[混淆矩阵](results/figures/qe.png) | 训练集按九类回答策略统计，测试集按真实类别逐行比较 |
| 分类成绩 | [metrics.json](results/metrics.json)、[metrics.csv](results/metrics.csv) | 混淆矩阵按真实类别排列行，预测类别排列列。S 的结果见 curves.csv |
| 各档数据量 | [curves.csv](results/curves.csv)、[runs.csv](results/runs.csv) | 完整训练的 repeat 为 −1，其余为 0 到 9。标准差取样本标准差 |
| 取样差异 | [paired.csv](results/paired.csv)、[intervals.csv](results/intervals.csv) | 同次取样的两份互补训练分别计分，再平均。差值为 W 减去 P |
| 答案排序、重复文本 | [groups.csv](results/groups.csv)、[checks.json](results/checks.json) | clean 排除与训练问题或候选句完全相同的 11 条验证记录 |
| 运行配置与复现 | [config.json](config.json)、[summary.json](results/summary.json) | 数据版本、依赖、损失、耗时及两次基线运行的核对结果 |

M 表示多数类，T 表示单词与相邻词组的 TF-IDF，D 表示把访谈分类器的明确回答概率直接当作含答案的概率，S 仅使用该概率训练逻辑回归，F 使用全部 1153 维特征。Q 和 V 分别只输入问题和候选句。A 为随机抽取记录，W 为每题一句，P 为每题两句。rank 为同题排序均分，同分计 0.5，both 为两句都分类正确的比例。各方法的 P、R、F1 分别记录在 p0、r0、f0 等字段。

## 数据和依赖

Hugging Face 上的四份资源均在 config.json 中固定 revision。使用 ailsntua/QEvasion 的 train 与 test，nyu-mll/glue 的 qnli 配置使用 train 与 validation。QNLI 的 test 仅核查是否公开标签。模型为 sentence-transformers/all-MiniLM-L6-v2 和 FacebookAI/roberta-base。训练采用 safetensors。遵循各数据集和模型的使用条件，公开文件仅包含代码、配置及汇总统计。

CPU 计算使用 Windows、Python 3.11.16 和 requirements.txt。训练 RoBERTa 使用 Linux、Python 3.10、RTX 3090 Ti 及 requirements-gpu.txt。两台计算机各在独立目录运行，使用各自的 Python 环境。图表使用 Microsoft YaHei。准备数据时使用官方 Hugging Face CLI，保持 CLI 与 Python 的 HF_HOME 设置相同。

在 Windows PowerShell 中进入仓库根目录，执行以下命令。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:HF_HOME = "$PWD\.work\hf"
.\download.ps1
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONHASHSEED = "114514"
$env:OMP_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python baselines.py results
& $python baselines.py repeat
```

download.ps1 需要 PATH 中有 `hf` 命令。已有全部固定版本的机器可直接指定已有的 HF_HOME。对于两次独立运行，baselines.py 均从头编码和训练，特征写入当前工作目录的 .work/features。两个进程在同一工作目录时请依次运行。数据效率实验核对每行的文本摘要和配置后才使用缓存。

在 Linux GPU 项目目录准备同版本的 QEvasion 和 RoBERTa。也可直接复用 Windows 下载到 .work/hf/hub 中的这两个公开资源的版本目录，保留 snapshots 下的文件及层次，传输符号链接时复制其指向的文件内容。不要复制整个用户配置目录。

```bash
mkdir -p .work/scratch
export TMPDIR="$PWD/.work/scratch" HF_HOME="$PWD/.work/hf"
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-gpu.txt
hf download ailsntua/QEvasion --repo-type dataset --revision 3afc18f0b582b3cfdb927822cff57ddc6e871f9c --include 'data/*.parquet'
hf download FacebookAI/roberta-base --revision e2da8e2f811d1448a5b465c236feacd80ffbac7b model.safetensors config.json vocab.json merges.txt tokenizer.json tokenizer_config.json
CUDA_VISIBLE_DEVICES=0 bash gpu.sh
```

gpu.sh 将两次训练输出到 results 和 repeat。各自的 roberta.npz 和 training.json 放入 Windows 项目下同名目录。CPU 和 GPU 两边都使用相同的 config.json。接着在前述 PowerShell 中执行以下命令。

```powershell
& $python evaluate.py results
& $python evaluate.py repeat
& $python check.py results repeat
& $python summary.py
& $python figures.py results
& $python efficiency.py tf
& $python efficiency.py dense
& $python analysis.py
& $python plots.py
& $python verify_public.py
```

## 选样与复算

实验使用随机种子 114514。sampling.py 用 SeedSequence 生成十组可复现的随机序列，分别用于训练行、问题以及每题内部的排列。部分预算取 104、1048、10474、31422 条，每档都有十次随机抽样。完整样本 104743 条，单独拟合一次。等预算比较只选择恰有两句的问题，保留两句都含答案的五组。抽样时只读问题和行号。每次 W1 与 W2 使用的记录并集和 P1 与 P2 相同。

efficiency.py 全部使用 6 个计算线程。并行运行时，tf 可分别指定 `--workers 2 --worker 0` 和 `--workers 2 --worker 1`，dense 同理分为 3 个进程，编号 0、1、2。所有进程完成后运行 analysis.py。不同计算设备与数值库可能带来小数差异。

分析以 5463 条验证记录的 Macro-F1 为主指标。每轮同时重抽十个抽样编号和 4100 个问题，问题下的记录共用权重，重新计算混淆矩阵。排序分析在 1361 个完整问题上重抽样。各重复实验先计算指标，再平均。对完整训练结果只重抽验证问题。区间取 5000 轮结果的第 2.5 和第 97.5 百分位数。

生成的 predictions.csv、cases.csv、example_selection.csv 和 efficiency_predictions.npz 保存在运行目录。早期访谈案例行号依次为 260、71、209、54、299。取样实验的案例按正确次数差值在两个方向各取两条，另取一条共同错误最多的记录。所有行号均从 0 开始。生成 predictions.csv 后可执行复核.ipynb。
