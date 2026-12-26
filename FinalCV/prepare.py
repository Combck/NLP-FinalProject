import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from settings import OUT, SEED, write, checksum
from common import cfg, load

assert cfg["seed"]==SEED


def split():
    data = load("qe_train")
    assert data.url.notna().all()
    parent = list(range(len(data)))

    def find(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in ["url","text_b"]:
        for ix in data.groupby(key,sort=False).indices.values():
            for i in ix[1:]:
                parent[find(i)]=find(ix[0])
    g = np.array([find(i) for i in range(len(data))])
    y = data.label.to_numpy()
    z = data.strategy.to_numpy()
    # 只用标签和行数平衡三个集合。用局部交换降低大访谈组带来的比例差异。
    sg = StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
    fold = np.full(len(data),-1,dtype=int)
    for k,(_,dev) in enumerate(sg.split(g,z,g)):
        fold[dev]=k
    keys,rev=np.unique(g,return_inverse=True)
    matrix=np.column_stack((np.ones(len(g)),np.eye(3)[y],np.eye(9)[z]))
    sums=np.zeros((len(keys),matrix.shape[1]))
    np.add.at(sums,rev,matrix)
    assign = fold[keys]
    assert np.array_equal(assign[rev],fold)
    target = sums.sum(0)/3
    w=np.array([10]+[3]*3+[1]*9)/target**2
    for step in range(200):
        totals=np.eye(3)[assign].T@sums
        change = 0.
        pick=None
        for a in range(3):
            for b in range(a+1,3):
                i=np.r_[np.flatnonzero(assign==a),len(keys)]
                j=np.r_[np.flatnonzero(assign==b),len(keys)]
                v=np.vstack([sums,np.zeros_like(target)])
                d=v[i,None,:]-v[None,j,:]
                diff=(2*w*d*(d+totals[b]-totals[a])).sum(-1)
                u,h=np.unravel_index(diff.argmin(),diff.shape)
                if diff[u,h]<change-1e-12:
                    change=diff[u,h]
                    pick=(i[u],j[h],a,b)
        if not pick:
            break
        i,j,a,b=pick
        if i<len(keys):
            assign[i]=b
        if j<len(keys):
            assign[j]=a
    fold = assign[rev]
    data["fold"]=fold
    data["group_id"]=rev
    assert set(fold)=={0,1,2}
    for key in ["url","text_b"]:
        assert data.groupby(key).fold.nunique().max()==1
    data[["row_id","fold","group_id","label","strategy"]].to_csv(OUT/"folds.csv",index=False)
    summary=[]
    for k,part in data.groupby("fold"):
        summary.append(dict(fold=int(k),n=len(part),sources=part.url.nunique(),groups=part.group_id.nunique(),
                            labels=np.bincount(part.label).tolist(),strategies=np.bincount(part.strategy).tolist()))
    write(OUT/"split.json",dict(seed=SEED,dataset=cfg["qe"],sha=checksum(OUT/"folds.csv"),folds=summary))
    print(summary)


if __name__=="__main__":
    split()
