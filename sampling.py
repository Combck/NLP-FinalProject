from hashlib import sha256

import numpy as np

from corpus import cfg


budgets = [104, 1048, 10474, 31422]
repeats = 10


def digest(ids):
    return sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()


def subsets(questions):
    # 只使用问题和行号选样。组的初始次序按问题首次出现的位置确定。
    assert len(questions) == 104743
    counts = questions.groupby(questions).transform("size")
    group = questions[counts.eq(2)]
    starts = group.groupby(group, sort=False).indices
    pairs = group.index.to_numpy()[np.array(list(starts.values()))]
    assert pairs.shape == (52298, 2)
    children = np.random.SeedSequence(cfg["seed"]).spawn(repeats)
    for k, child in enumerate(children):
        ra, rb, rc = [np.random.default_rng(i) for i in child.spawn(3)]
        order = ra.permutation(len(questions))
        mixed = pairs[rb.permutation(len(pairs))]
        flip = rc.integers(2, size=len(mixed))
        mixed = np.take_along_axis(mixed, np.column_stack((flip, 1-flip)), axis=1)
        for b in budgets:
            pool = mixed[:b]
            w1, w2 = pool.T
            p1, p2 = pool[::2].ravel(), pool[1::2].ravel()
            assert np.array_equal(np.sort(np.r_[w1,w2]),np.sort(np.r_[p1,p2]))
            assert len(np.unique(pool)) == 2*b
            for arm, ids in zip(["A","W1","W2","P1","P2"], [order[:b],w1,w2,p1,p2]):
                assert len(ids) == len(np.unique(ids)) == b
                if arm != "A":
                    assert questions.iloc[ids].nunique() == (b if arm.startswith("W") else b//2)
                yield k, b, arm, ids
    yield -1, len(questions), "A", np.arange(len(questions))
