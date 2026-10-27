"""Detached completion audit, automatic reports, compiled paper, portable bundle."""
import csv,datetime,fcntl,hashlib,json,math,os,statistics as st,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);OUT=Path('experiments/results/rl')
lock=(OUT/'finalizer.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
python=str(ROOT/'bin/python')

def complete(path,count):
    try:
        d=json.load(open(path));return d.get('status')=='complete' and len(d['results'])==count and all(r['verified'] for r in d['results'])
    except (OSError,ValueError,KeyError):return False

attempts=0
while not (complete(OUT/'evaluation-best.json',1800) and complete(OUT/'evaluation-default.json',1800) and complete('experiments/results/mixtral/rl-integration.json',36)):
    pid=int((OUT/'runner.pid').read_text())
    try:alive=Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[0]!='Z'
    except OSError:alive=False
    if not alive:
        if attempts>=2:raise RuntimeError('Pipeline incomplete after two automatic resume attempts; inspect logs')
        log=(OUT/f'automatic-resume-{attempts}.log').open('w')
        runner=subprocess.Popen([python,'experiments/rl/run_extension.py'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (OUT/'runner.pid').write_text(str(runner.pid));attempts+=1
        print(f'Automatically resumed unfinished stages as PID {runner.pid}',flush=True)
    (OUT/'automation-status.json').write_text(json.dumps(dict(status='waiting for experiments',checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),runner_pid=pid,automatic_retries=attempts),indent=2)+'\n')
    time.sleep(15)
print('All required saved experiments complete; validating and generating reports',flush=True)
for command in [['experiments/core/analyze.py'],['experiments/core/analyze_supplement.py'],['experiments/core/paper.py'],['experiments/mixtral/analyze.py'],['experiments/mixtral/paper.py'],['experiments/rl/analyze.py']]:
    subprocess.run([python,*command],check=True)
# Validate all core result files and exact experiment counts before completion.
core=Path('experiments/results/full');count=0
for path in core.glob('*.json'):
    d=json.load(path.open())
    if isinstance(d,dict) and 'results' in d:
        assert all(r.get('verified',False) for r in d['results']),path
        count+=len(d['results'])
assert count==3492,count
for label in ('trained-best','trained-default'):assert complete(f'experiments/results/mixtral/{label}.json',54)
for phase in ('best','default'):
    for variant in ('history','static'):
        for seed in (11,23,47):
            d=json.load(open(OUT/f'training-{phase}-{variant}-{seed}.json'));assert d['steps']==2000 and len(d['records'])==2000
# Use actual measured values to prepare the project-level summary.
mix=list(csv.DictReader(open('experiments/results/mixtral/summary.csv')))
rl=list(csv.DictReader(open(OUT/'replay-summary.csv')))
full=list(csv.DictReader(open(OUT/'full-model-summary.csv')))
lines=['# Final project results: DGX-1 topology-aware MoE communication','',
'## Completion and primary findings','',
'The core proposal experiments and the requested bounded RL extension have completed. The project includes actual pretrained Mixtral 8x7B inference; random-weight model results and their derived replays have been deleted. All recorded correctness checks passed. Completed does not mean that the proposed scheduler outperformed NCCL.', '',
'Actual pretrained-model performance at 1024 input tokens per GPU (four GPUs; median across five input trials):','',
'| Mapping | Method | Full-model prefill latency ms | Aggregate prompt tokens/s |','|---|---|---|---|']
for r in mix:
    if r['phase']=='prefill' and r['context']=='1024':lines.append(f'| {r["run"]} | {r["method"]} | {float(r["median_ms"]):.2f} | {float(r["median_tokens_s"]):.1f} |')
lines+=['','Actual cached autoregressive decoding (128-token prompts, 32 incremental calls; median across three trials):','',
'| Mapping | Method | Aggregate generated tokens/s |','|---|---|---|']
for r in mix:
    if r['phase']=='decode':lines.append(f'| {r["run"]} | {r["method"]} | {float(r["median_tokens_s"]):.1f} |')
lines+=['',
'Prompt tokens/s and generated tokens/s are different metrics. Topology-aware staging must be judged against NCCL at the same mapping; placement must be judged using the same method. The data retain scheduler regressions rather than treating model prediction accuracy or lower modeled cost as speed.', '',
'## RL extension','',
'Six small actor-critic scheduling policies (three seeds, history/static variants) were trained for 24,000 real measured GPU communication actions in total, on routing from disjoint pretrained-model text inputs. They select among NCCL, Birkhoff, and topology-aware execution; they do not train Mixtral weights. Frozen policies were tested on 400 held-out matrices across two placements, producing 3,600 verified method/matrix conditions. A predeclared seed was then deployed in actual full pretrained-model inference for 36 additional timing conditions.', '',
'| Mapping | Policy | Benefit vs fixed NCCL | Benefit vs topology heuristic | Regressions >5% vs NCCL |','|---|---|---|---|---|']
for r in rl:
    if r['mode'].startswith('rl_'):lines.append(f'| {r["placement"]} | {r["mode"]} | {float(r["geomean_speedup_vs_nccl"]):.3f}x | {float(r["geomean_speedup_vs_topology"]):.3f}x | {100*float(r["fraction_slower_than_nccl_by_5pct"]):.1f}% |')
lines+=['','Ratios above one favor the learned policy. The RL report includes training wall time, action fractions, decision overhead, the static-history ablation, and both improvements and regressions.', '',
'| Full pretrained deployment | Prompt tokens/GPU | Method | Aggregate tokens/s |','|---|---|---|---|']
for r in full:
    if r['phase']=='decode' or r['context']=='1024':lines.append(f'| {r["phase"]} | {r["context"]} | {r["method"]} | {float(r["median_tokens_s"]):.1f} |')
lines+=['','## Evidence and artifacts','',
'- [Pretrained Mixtral results](results/mixtral/REPORT.md): 108 actual full-model conditions, raw samples, real trained routing, independent HF layer checks, throughput and communication figures.',
'- [RL results](results/rl/REPORT.md): training and held-out evaluation, source/checkpoints, and actual-model policy deployment.',
'- [Standalone communication study](results/full/REPORT.md): 3,492 supporting calibration, synthetic communication, validation, ablation, and process-repeat conditions. These are networking benchmarks, not model throughput results.',
'- [Proposal completion audit](PROJECT_STATUS.md) and [original proposal](research-plan.tex).',
'- [Combined editable paper](results/project-results.tex) and [compiled PDF](results/project-results.pdf).',
'- [Reproduction instructions](mixtral/README.md) and [RL instructions](rl/README.md).', '',
'## Scope and limits','',
'The candidate pool is GPUs 2–7; existing work on GPU 1 and GPU 0 graphics were excluded. All jobs use at most four GPUs. Synthetic communication tests cover three and four ranks; full-precision pretrained-model tests use four. Placement search covers all 120/360 feasible model-scored mappings within that six-GPU pool, while only selected mappings are empirically tested. A modeled optimum is not an empirical runtime oracle.', '',
'NVLink hardware throughput counters were queried and return N/A; achieved per-pair/aggregate payload bandwidth is provided instead. Shared-host activity is not isolated, and input trials within jobs do not establish independent-day reproducibility. This is a custom reference PyTorch expert-parallel runtime, not an optimized serving-engine ceiling. The actual checkpoint, all trained experts, original top-2 routing, and real text inputs are used. No Mixtral training or fine-tuning is claimed.', '',
'Dynamic expert migration and explicit multi-hop relays were designated stretch goals in the proposal and are not implemented. The optional RL extension requested by the user is implemented and measured. No claim is made that all possible topology-aware schedulers or learned policies behave like this implementation.', '']
Path('experiments/FINAL_REPORT.md').write_text('\n'.join(lines))
# Append measured RL extension to the pretrained paper to make a unified artifact.
tex=Path('experiments/results/mixtral/pretrained-results.tex').read_text()
synrows=[]
for path in sorted(Path('experiments/results/full').glob('evaluation-*.json')):
    d=json.load(path.open());lookup={(r['trial'],r['pattern'],r['elements_per_rank'],r['method']):r for r in d['results']}
    top=[r for r in d['results'] if r['method']=='topology']
    ratios={reference:math.exp(st.mean(math.log(lookup[r['trial'],r['pattern'],r['elements_per_rank'],reference]['dynamic_median_us']/r['dynamic_median_us']) for r in top)) for reference in ('nccl','birkhoff')}
    decision=st.median(r['decision_median_us'] for r in top)
    synrows.append(f'{len(d["mapping"])} & {path.stem.split("-",2)[2]} & {ratios["nccl"]:.3f} & {ratios["birkhoff"]:.3f} & {decision:.0f} '+r'\\')
synthetic=r'''\section{Topology calibration and standalone core study}
The candidate pool is GPUs 2--7. Three calibration jobs cover all 30 directed pairs with six message sizes from 1 KiB to 16 MiB and selected concurrent full one-to-one permutations, totaling 297 verified conditions. Each uses four warmups and 20 timed repetitions. Nonnegative latency/byte fits provide the scheduler cost model; empirical stage inflation uses selected measured concurrent edge sets. Held-out message sizes on a subset of pairs give median absolute relative prediction errors of 5.6\% for pairs and 10.8\% for concurrent stages. These are model diagnostics, not throughput improvements. NVLink hardware throughput counters were probed and return N/A; achieved pair bandwidth is measured instead.

\begin{figure}[t]\centering\includegraphics[width=\columnwidth]{full/pair-bandwidth.pdf}
\caption{Directed isolated NCCL P2P achieved bandwidth at 16 MiB within the available GPU pool. This is payload bytes/time including host dispatch and completion, not hardware link utilization.}\end{figure}

Static placement minimizes the sum of directed fitted costs on average synthetic training traffic (seeds 0--9). It exhaustively scores $P(6,3)=120$ and $P(6,4)=360$ mappings. A separate greedy rank-affinity heuristic follows the NVTAGS placement principle without running NVTAGS. We empirically compare default, heuristic, modeled-best, and modeled-worst mappings. The modeled optimum is not a measured runtime oracle. Three-rank heuristic and exhaustive mappings coincide.

The standalone sweep uses six patterns (balanced, hotspot weights 4 and 16, Zipf exponent 1.5, exponential random skew, sparse cyclic), three source volumes (16 KiB, 1 MiB, 16 MiB), five disjoint test seeds 1000--1004, and three schedulers at seven distinct mappings: 1890 verified conditions. Source volume includes self traffic and is held fixed across patterns. Method/pattern/size/seed conditions are randomly ordered within each process group. Each has 20 communication-only samples and ten dynamic-path samples after warmup; the latter charges metadata gathering, CPU matrix materialization, decision, and execution. Maximum-rank reductions occur after timing. Placement effects are evaluated using NCCL only; scheduling comparisons hold placement fixed.

\begin{table}[t]\centering\scriptsize
\begin{tabular}{llrrr}\hline
Ranks & Placement & vs NCCL & vs Birkhoff & Plan $\mu$s\\\hline
'''+ '\n'.join(synrows)+r'''
\hline\end{tabular}
\caption{Standalone dynamic-path benefit of topology staging, geometric mean over matched pattern/size/seed conditions. Above one favors topology; all regressions are retained.}\end{table}

The selected three-rank placement gives 1.997x aggregate NCCL communication benefit over default; four-rank heuristic and exhaustive choices give 2.378x and 2.327x in this sweep. Topology staging improves over Birkhoff on tested three-rank mappings but loses to NCCL in aggregate at every mapping. Four-rank staged comparisons are mixed. Contention-model ablation has essentially no aggregate benefit (0.995x at three ranks, 1.001x at four). Fresh-process default-placement repeats retain the negative NCCL comparison. Synthetic bootstrap intervals resample matched input seeds within a job and do not imply independent-day significance.

Calibration, standalone communication evaluation, held-out validation, contention ablations, and process repeats contain 3492 verified conditions. Actual pretrained routing and full-model measurements below provide all retained model-performance evidence. The RL extension adds held-out replay of actual trained routes.

'''
tex=tex.replace(r'\section{Model and expert-parallel implementation}',synthetic+r'\section{Model and expert-parallel implementation}')
tex=tex.replace('Topology-Aware MoE Communication on a V100 DGX-1: Experiments with Pretrained Mixtral 8x7B','Topology-Aware Scheduling for Dynamic Mixture-of-Experts Communication on a DGX-1')
tex=tex.replace(r'\end{abstract}','The study also includes the three/four-rank standalone calibration and placement sweep, followed by a measured contextual-policy extension. Neither the staged implementation nor learned policies outperform fixed NCCL overall after their overhead.\n'+r'\end{abstract}')

rlrows=[]
for r in rl:
    if r['mode'].startswith('rl_'):
        rlrows.append(f"{r['placement']} & {r['mode'].replace('_', ' ')} & {float(r['geomean_speedup_vs_nccl']):.3f} & {float(r['geomean_speedup_vs_topology']):.3f} "+r'\\')
section=r'''\section{Measured RL extension}
After completing the core experiments, we train small contextual actor-critic scheduling policies using actual GPU communication rewards. The action space is NCCL, Birkhoff staging, and topology-aware staging. State has 39 features from the traffic matrix, static costs, and optional recent per-action completion EWMAs. The 1412-parameter network has a 32-unit tanh trunk and actor/critic heads. Gamma is zero: this is a contextual bandit, not a long-horizon placement policy. Training changes only the scheduling policy, never Mixtral weights.

Training uses actual pretrained routing from disjoint WikiText input trials 10--12; trials 20--22 are held out. Three seeds and history/static variants each train 2000 steps on each of two placements, giving 24000 measured actions. Reward is negative log completion time, with metadata, policy coordination, scheduling, communication, and required state feedback included. Optimizer cost is additionally recorded as training wall overhead. A 0.02 entropy penalty, Adam learning rate 0.002, critic baseline, and clipped gradients are used. The history ablation zeros history features and omits unnecessary state-feedback cost.

Frozen agents are evaluated on 200 held-out matrices per placement with randomized method order and three repetitions, producing 3600 verified replay conditions. Communication replay uses sentinel FP16 values of exactly the recorded trained routing sizes; expert compute is absent from replay. Therefore we additionally deploy seed 11, fixed before training, in the actual full pretrained model on held-out text, comparing NCCL with both learned variants. This adds 36 verified full-model timing conditions. Learned inference, action broadcast, and dynamic-state feedback are charged to end-to-end model time.

\begin{table}[t]\centering\scriptsize
\begin{tabular}{llrr}\hline
Placement & Policy & vs NCCL & vs topology\\\hline
'''+ '\n'.join(rlrows)+r'''
\hline\end{tabular}
\caption{Geometric mean held-out replay benefit. Above one favors the learned policy. Complete training costs, action fractions, workload regressions, and actual-model deployment throughput are retained in the RL report and CSV files.}
\end{table}

Choosing NCCL can improve over the topology heuristic without adding a new communication algorithm. Its action fraction must be inspected alongside performance. A policy that selects NCCL still pays decision and coordination costs; this experiment retains those regressions. Recent-state benefit requires comparison against the static-feature ablation, not merely against a slower staged backend. Held-out inputs do not establish generalization to unseen hardware or eliminate shared-host interference.

'''
tex=tex.replace(r'\section{Limits and interpretation}',section+r'\section{Limits and interpretation}')
# Paths are relative to the result root where the combined paper is compiled.
tex=tex.replace('{trained-throughput.pdf}','{mixtral/trained-throughput.pdf}').replace('{trained-communication.pdf}','{mixtral/trained-communication.pdf}')
tex=tex.replace('Learned policies, migration, and explicit relays remain optional, unimplemented extensions.','The measured RL extension is reported above; migration and explicit relays remain unimplemented stretch goals.')
paper=Path('experiments/results/project-results.tex')
# Preserve the integrated manuscript; legacy synthesis predates follow-up results.
if not paper.exists() or not paper.read_text().startswith('% Integrated manuscript:'):
    paper.write_text(tex)
for directory,filename in [('experiments/results/full','results-paper.tex'),('experiments/results/mixtral','pretrained-results.tex'),('experiments/results','project-results.tex')]:
    with open(Path(directory)/'paper-build-final.log','w') as log:
        for _ in range(2):subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',filename],cwd=directory,stdout=log,stderr=subprocess.STDOUT,check=True)
# Mark audit only after all validations and document builds pass.
status=Path('experiments/PROJECT_STATUS.md').read_text().replace('| Running |','| Complete |').replace('| Pending |','| Complete |').replace('| In progress |','| Complete |')
if 'Final audit passed:' not in status:status+='\nFinal audit passed: both core pretrained runs, all six trained policies on both placements, both held-out replay jobs, and full pretrained policy inference are complete. See FINAL_REPORT.md.\n'
Path('experiments/PROJECT_STATUS.md').write_text(status)
readme=Path('experiments/README.md').read_text()
if not readme.startswith('> Final results:'):readme='> Final results: [FINAL_REPORT.md](FINAL_REPORT.md), including actual pretrained Mixtral and the measured RL extension.\n\n'+readme
Path('experiments/README.md').write_text(readme)
manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('experiments/core','experiments/mixtral','experiments/rl') for p in Path(folder).glob('*.py')}
Path('experiments/results/project-source-sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
Path('experiments/COMPLETE.json').write_text(json.dumps(dict(status='complete',timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),standalone_verified_conditions=3492,standalone_sequence_conditions=0,core_pretrained_conditions=108,rl_measured_training_actions=24000,rl_heldout_verified_conditions=3600,rl_pretrained_integration_conditions=36,hardware_counter_status='NVLink throughput reports N/A; pair achieved bandwidth measured',stretch_goals_not_required=['expert migration','explicit relays']),indent=2)+'\n')
subprocess.run(['tar','--exclude=__pycache__','--exclude=validation-only-tiny-checkpoint','-czf','experiments/complete-project.tar.gz','experiments/core','experiments/mixtral','experiments/rl','experiments/results','experiments/README.md','experiments/PROJECT_STATUS.md','experiments/FINAL_REPORT.md','experiments/COMPLETE.json','experiments/research-plan.tex'],check=True)
(OUT/'automation-status.json').write_text(json.dumps(dict(status='complete',timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+'\n')
print('FINAL AUDIT COMPLETE: saved final report, compiled paper, raw results, policies, and complete-project.tar.gz',flush=True)
