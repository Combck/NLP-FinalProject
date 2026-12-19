import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out=Path("results")
figures=out/"figures"
figures.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False})
ci=pd.read_csv(out/"intervals.csv")
runs=pd.read_csv(out/"runs.csv")
diff=pd.read_csv(out/"paired.csv")
colors=["#175486","#b35b22","#157364"]


def setup(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",lw=.65,color="#dddddd")
    ax.tick_params(length=3)


def save(fig,name):
    fig.savefig(figures/name,dpi=260,bbox_inches="tight",pad_inches=.07)
    plt.close(fig)


fig,ax=plt.subplots(figsize=(7.5,3.8),layout="constrained")
setup(ax)
for i,(model,label) in enumerate([("F","完整句对"),("S","仅用源任务分数"),("T","TF-IDF")]):
    arr=ci[(ci.metric=="macro")&(ci.model==model)]
    x=arr.budget
    ax.plot(x,arr.estimate,marker=["o","s","^"][i],markersize=5,lw=1.65,label=label,color=colors[i])
    ax.fill_between(x,arr.lower,arr.upper,color=colors[i],alpha=.13)
ax.axhline(runs[runs.model=="D"].macro.item(),color="#333333",ls="--",lw=1,label="直接复用")
ax.set_xscale("log")
ax.set_xticks(x,[f"{v:,}" for v in x])
ax.minorticks_off()
ax.legend(loc="lower center",bbox_to_anchor=(.5,1.0),ncol=4,frameon=False,columnspacing=1.4)
ax.set_ylabel("Macro-F1")
ax.set_xlabel("训练标签数（对数刻度）")
save(fig,"curve.png")

fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout="constrained")
for ax,metric,label in zip(axes,["macro","rank"],["逐条分类的 Macro-F1","同题排序得分"]):
    setup(ax)
    ax.axhline(0,ls="--",color="0.35",lw=1)
    arr=ci[(ci.metric==metric)&(ci.model=="W-P")]
    for j,r in enumerate(arr.itertuples()):
        pts=diff.loc[diff.budget.eq(r.budget),"delta_"+metric]*100
        offsets=np.linspace(-.13,.13,len(pts))
        ax.scatter(j+offsets,pts,s=15,color="#a3b6c1",alpha=.86)
        ax.vlines(j,r.lower*100,r.upper*100,lw=1.7,color=colors[0])
        ax.scatter(j,r.estimate*100,zorder=4,marker="D",color=colors[1],s=27)
    ax.set_xticks(range(4),["0.1%","1%","10%","30%"])
    ax.set_title(label,fontsize=11,pad=8)
    ax.set_ylabel("每题一句减去每题两句（百分点）",fontsize=9)
    ax.set_xlabel("训练标注比例")
save(fig,"paired.png")

fig,axes=plt.subplots(1,2,figsize=(7.6,3.3),layout="constrained")
for ax,model,title in zip(axes,["qe_roberta","qe_tf2"],["RoBERTa","TF-IDF"]):
    mat=np.array(json.loads((out/"metrics.json").read_text())[model]["confusion"])
    ax.imshow(mat,cmap="Blues",vmin=0,vmax=206,aspect="auto")
    for (i,j),num in np.ndenumerate(mat):
        ax.text(j,i,num,ha="center",va="center",color="white" if num>110 else "#172b42",fontsize=12)
    cats=["明确回答","模糊回答","明确不回答"]
    ax.set_xticks(range(3),cats,fontsize=9)
    ax.set_yticks(range(3),cats,fontsize=9)
    ax.set_xlabel("预测类别")
    ax.set_title(title,fontsize=11)
axes[0].set_ylabel("真实类别")
save(fig,"qe.png")
