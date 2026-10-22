import itertools
import json
import statistics
from pathlib import Path
from scheduling import pair_cost, traffic


def fit(paths, output):
    measurements = {}; concurrent = []
    for path in paths:
        for row in json.loads(Path(path).read_text())['results']:
            if row['kind'] == 'pair':
                u,v,size = row['edges'][0]
                measurements.setdefault(f'{u},{v}', []).append((size,row['median_us']))
            else: concurrent.append(row)
    pairs = {}
    for key, values in measurements.items():
        xs = [x for x,y in values]; ys = [y for x,y in values]
        xm = statistics.mean(xs); ym = statistics.mean(ys)
        slope = max(0.,sum((x-xm)*(y-ym) for x,y in values)/sum((x-xm)**2 for x in xs))
        alpha = max(0.,ym-slope*xm)
        if ym-slope*xm < 0:
            slope = sum(x*y for x,y in values)/sum(x*x for x in xs)
        errors = [abs(alpha+slope*x-y)/y for x,y in values]
        pairs[key] = dict(alpha_us=alpha,us_per_byte=slope,mean_relative_fit_error=statistics.mean(errors),measurements=values)
    model = dict(pairs=pairs,contention={})
    factors = {}
    for row in concurrent:
        key = ';'.join(sorted(f'{u},{v}' for u,v,size in row['edges']))
        predicted = max(pair_cost(model,u,v,size//4) for u,v,size in row['edges'])
        factors.setdefault(key,[]).append(row['median_us']/max(predicted,1e-9))
    model['contention'] = {k:max(1.,statistics.median(v)) for k,v in factors.items()}
    model['contention_samples'] = factors
    Path(output).write_text(json.dumps(model,indent=2)+'\n')
    return model


def placements(model, available, n):
    # Training traffic uses disjoint seeds from evaluation. Sum over mixed patterns.
    training = [traffic(n,4194304,p,seed) for p in ['balanced','hotspot_4','hotspot_16','zipf','random','sparse'] for seed in range(10)]
    average = [[statistics.mean(t[i][j] for t in training) for j in range(n)] for i in range(n)]
    def score(mapping):
        return sum(pair_cost(model,mapping[i],mapping[j],average[i][j]) for i in range(n) for j in range(n) if i != j)
    scored = sorted((score(p),p) for p in itertools.permutations(available,n))
    # Explicit topology-affinity greedy, inspired by placement principle, not NVTAGS implementation.
    affinity = [[average[i][j]+average[j][i] for j in range(n)] for i in range(n)]
    ranks = sorted(range(n),key=lambda i: -sum(affinity[i]))
    best = None
    for start in available:
        mapping = {ranks[0]:start}
        for r in ranks[1:]:
            gpu = min((g for g in available if g not in mapping.values()),key=lambda g:sum(pair_cost(model,g,v,average[r][s])+pair_cost(model,v,g,average[s][r]) for s,v in mapping.items()))
            mapping[r] = gpu
        candidate = tuple(mapping[i] for i in range(n))
        if best is None or score(candidate) < best[0]: best = (score(candidate),candidate)
    return dict(default=list(available[:n]), heuristic=list(best[1]), exhaustive=list(scored[0][1]), worst=list(scored[-1][1]),
                objective='sum directed alpha+bytes/B on average training matrix; self and zero transfers excluded',
                candidates=len(scored), ranking=[dict(score_us=s,mapping=list(p)) for s,p in scored],training_seeds=list(range(10)))
