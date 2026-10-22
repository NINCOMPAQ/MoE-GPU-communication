"""Small-rank direct endpoint schedulers. All counts are int32 elements."""
import itertools
import random
from functools import lru_cache

@lru_cache(None)
def permutations(n):
    return tuple(itertools.permutations(range(n)))


def traffic(n, total, pattern, seed):
    rng = random.Random(seed)
    rows = []
    hotspot = seed % n
    for i in range(n):
        if pattern == 'balanced':
            w = [1.] * n
        elif pattern.startswith('hotspot'):
            factor = float(pattern.split('_')[1])
            w = [factor if j == hotspot else 1. for j in range(n)]
        elif pattern == 'zipf':
            order = list(range(n)); rng.shuffle(order)
            w = [1. / (order[j]+1)**1.5 for j in range(n)]
        elif pattern == 'sparse':
            w = [float(j == (i+1+seed%(n-1))%n) for j in range(n)]
        elif pattern == 'random':
            w = [rng.expovariate(1.) for _ in range(n)]
        else:
            raise ValueError(pattern)
        row = [int(total*x/sum(w)) for x in w]
        row[max(range(n), key=lambda j: w[j])] += total-sum(row)
        rows.append(row)
    return rows


def birkhoff(t):
    """Pad remote demand to equal row/column sums, then exact integer BvN.

    Dummy traffic is never transmitted. Each matching removes its smallest
    positive padded demand, splitting actual edges as needed.
    """
    n = len(t)
    real = [[t[i][j] if i != j else 0 for j in range(n)] for i in range(n)]
    padded = [r[:] for r in real]
    load = max([sum(r) for r in real]+[sum(real[i][j] for i in range(n)) for j in range(n)], default=0)
    rd = [load-sum(r) for r in real]
    cd = [load-sum(real[i][j] for i in range(n)) for j in range(n)]
    for i in range(n):
        for j in range(n):
            q = min(rd[i], cd[j]); padded[i][j] += q; rd[i] -= q; cd[j] -= q
    stages = []
    while any(map(any, padded)):
        perm = next(p for p in permutations(n) if all(padded[i][p[i]] > 0 for i in range(n)))
        q = min(padded[i][perm[i]] for i in range(n))
        stage = []
        for i, j in enumerate(perm):
            take = min(q, real[i][j])
            if take:
                stage.append((i,j,take)); real[i][j] -= take
            padded[i][j] -= q
        if stage:
            stages.append(stage)
    return stages


def pair_cost(model, u, v, elements):
    if not elements or u == v:
        return 0.
    m = model['pairs'][f'{u},{v}']
    return m['alpha_us'] + 4*elements*m['us_per_byte']


def stage_cost(stage, mapping, model):
    costs = [pair_cost(model, mapping[i], mapping[j], q) for i,j,q in stage]
    # Empirical concurrency inflation depends on physical edge set and size.
    key = ';'.join(sorted(f'{mapping[i]},{mapping[j]}' for i,j,q in stage))
    factor = model.get('contention', {}).get(key, 1.)
    return max(costs, default=0.) * factor


def topology(t, mapping, model, contention=True):
    """Greedy full-edge matchings, with BvN candidate guarded by model cost.

    At each step maximize sum of predicted edge durations / stage duration.
    The same edge never appears twice in this greedy candidate. This is a
    bounded small-n heuristic, not a claim of optimal communication scheduling.
    """
    n = len(t)
    active_model = model if contention else dict(model, contention={})
    remaining = [[t[i][j] if i != j else 0 for j in range(n)] for i in range(n)]
    stages = []
    while any(map(any, remaining)):
        best = None
        for p in permutations(n):
            s = [(i,j,remaining[i][j]) for i,j in enumerate(p) if remaining[i][j]]
            if not s:
                continue
            durations = [pair_cost(model,mapping[i],mapping[j],q) for i,j,q in s]
            cost = stage_cost(s, mapping, active_model)
            key = (sum(durations)/max(cost, 1e-9), sum(durations), -len(s))
            if best is None or key > best[0]:
                best = (key,s)
        s = best[1]; stages.append(s)
        for i,j,q in s:
            remaining[i][j] = 0
    base = birkhoff(t)
    return min([base,stages], key=lambda ss: sum(stage_cost(s,mapping,active_model) for s in ss))


def validate(t, stages):
    n = len(t); seen = [[0]*n for _ in range(n)]
    for s in stages:
        assert len({i for i,j,q in s}) == len(s)
        assert len({j for i,j,q in s}) == len(s)
        for i,j,q in s:
            assert i != j and isinstance(q,int) and q > 0
            seen[i][j] += q
    assert seen == [[q if i != j else 0 for j,q in enumerate(row)] for i,row in enumerate(t)]
