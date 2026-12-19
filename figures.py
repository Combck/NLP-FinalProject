import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch

from corpus import adapt, cfg, load_qe


def save(fig, name):
    fig.savefig(out/name, dpi=240, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def bars(ax, names, series, shades, limit):
    y = np.arange(len(names))
    height = .72 / len(series)
    for i, (values, shade) in enumerate(zip(series, shades)):
        rect = ax.barh(y+(i-(len(series)-1)/2)*height, values, height*.88, color=shade)
        ax.bar_label(rect, padding=3, fontsize=10)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


out = Path(sys.argv[1])
ds = load_qe()
train, test = (adapt(ds[s], "qe") for s in ["train", "test"])
font_manager.findfont("Microsoft YaHei", fallback_to_default=False)
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"axes.titleweight":"bold",
                     "axes.titlepad":10,"text.color":"#182c45","axes.labelcolor":"#182c45",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False})
blue, teal, gold = "#245389", "#11847b", "#b95826"
fig, axs = plt.subplots(1,2,figsize=(9,3.6),layout="constrained",width_ratios=[.92,1.2])
bars(axs[0],["明确回答","模糊回答","明确不回答"],
     [data.label.value_counts().sort_index() for data in (train,test)], [blue,teal],2700)
axs[0].set_title("回答清晰度（条）",loc="left")
axs[0].legend(handles=[Patch(color=blue,label="训练集"),Patch(color=teal,label="测试集")],
              ncol=2,frameon=False,loc="upper left",bbox_to_anchor=(-.05,-.01))
names = ["显性回答","隐性回答","回避问题","笼统回答","转移话题","部分回答","拒绝回答","声称不知情","要求澄清"]
counts = train.evasion_label.value_counts().reindex(cfg["fine"])
bars(axs[1],names,[counts],[blue],1320)
axs[1].set_title("训练集的九类回答策略（条）",loc="left")
save(fig, "labels.png")

fig, axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
names = ["明确回答","模糊回答","明确不回答"]
for ax, key, label in zip(axes,["words_a","words_b"],["问题长度","回答长度"]):
    for i, data in enumerate([train,test]):
        ys = np.arange(3)*2.5+i
        vals = [data.loc[data.label==j,key].to_numpy() for j in range(3)]
        box = ax.boxplot(vals,positions=ys,orientation="horizontal",patch_artist=True,
                         showfliers=False,whis=(5,95),widths=.68,medianprops={"color":"white","lw":2})
        for rect in box["boxes"]:
            rect.set_facecolor([blue,teal][i])
            rect.set_edgecolor("none")
        for y,v in zip(ys,vals):
            ax.text(np.percentile(v,95)*1.1, y, f"{np.median(v):g}",va="center",fontsize=9)
    ax.set_title(label+"（词）",loc="left")
    ax.set_yticks(np.arange(3)*2.5+.5,names if ax==axes[0] else [""]*3)
    ax.set_ylim(6.4,-.8)
    ax.set_xscale("log")
    ticks = [1,2,5,10,20,50] if key=="words_a" else [1,5,20,100,500,2000]
    ax.set_xticks(ticks,[str(v) for v in ticks])
    ax.set_xlim(.9,65 if key=="words_a" else 2450)
    ax.minorticks_off()
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#dbe1eb")
fig.legend(handles=[Patch(color=blue,label="训练集"),Patch(color=teal,label="测试集")],
           ncol=2,frameon=False,loc="outside lower center")
save(fig, "lengths.png")

if "--eda" in sys.argv:
    sys.exit(0)

metrics = json.loads((out/"metrics.json").read_text(encoding="utf8"))
models = ["qe_tf1","qe_tf2","qe_minilm","qe_hierarchy","qe_roberta","qe_adjusted"]
titles = ["TF-IDF 单词","TF-IDF 单词与二元词组","MiniLM 直接分类","MiniLM 两步分类","RoBERTa 直接分类","RoBERTa 频数校正"]
fig, axes = plt.subplots(2,3,figsize=(9,5.1),layout="constrained")
for i,(ax,key,title) in enumerate(zip(axes.flat,models,titles)):
    cm = np.array(metrics[key]["confusion"])
    ax.imshow(cm,cmap="Blues",vmin=0,vmax=206,aspect="auto")
    for (r,c),count in np.ndenumerate(cm):
        ax.text(c,r,str(count),ha="center",va="center",color="white" if count>110 else "#102644",fontsize=12)
    ax.set_title(title,fontsize=10)
    ax.set_xticks(range(3),["明确","模糊","不回答"])
    ax.set_yticks(range(3),["明确","模糊","不回答"] if i%3==0 else [""]*3)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
save(fig,"confusion.png")
