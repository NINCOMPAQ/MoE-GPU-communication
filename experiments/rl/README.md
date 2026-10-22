# Optional RL scheduling extension

This trains scheduling policies, **not Mixtral weights**. Core pretrained-model experiments completed before any RL training. The actor chooses one valid backend from NCCL, Birkhoff staging, and topology-aware staging.

[Measured results](../results/rl/REPORT.md) include training cost, held-out regressions/improvements, the history ablation, action fractions, and actual full-model inference with the learned policies.

## Design

- A one-step contextual actor-critic (contextual bandit, gamma=0), not a long-horizon migration agent.
- 39 traffic/topology/history features, 32-unit tanh hidden layer, categorical actor and scalar critic, 1,412 parameters.
- Three seeds: 11, 23, 47. Two variants: recent communication history and static features only.
- Each agent trains 2,000 actual measured GPU communication actions on each of two placements, totaling 4,000 actions/agent and 24,000 actions overall. Adam learning rate .002, entropy coefficient .02, gradient clipping at 1.0.
- Real routing from the full pretrained Mixtral checkpoint and WikiText. Training input trials 10–12 and held-out input trials 20–22 are disjoint from each other and the original core input trials 0–4.
- 200 held-out trace matrices per placement, nine methods (three fixed and six learned), three repetitions: 3,600 verified held-out method/matrix conditions.
- Actual full-model deployment uses seed 11 fixed before training, not chosen from held-out performance. Both policies and fixed NCCL run on matched held-out text: 27 prefill conditions and nine cached greedy decode sequences.

Replay uses sentinel FP16 payload values with sizes from actual pretrained routing. It measures communication with those trained routing matrices, not expert compute. The final full-model deployment executes all actual trained experts. Policy inference, action broadcast, and required recent-state feedback are included in deployment timing. Static-history evaluation omits unnecessary feedback, so the cost of collecting dynamic state is visible.

## Run

From the moe-env root, with core pretrained results complete and selected GPUs free:

```bash
bin/python experiments/rl/run_extension.py
bin/python experiments/rl/analyze.py
```

The launcher captures disjoint trained traces, trains on both placements, freezes agents, evaluates both held-out replays, then executes the policies in actual pretrained-model inference. It reuses completed training placements and held-out evaluations. The full-model policy stage reruns when invoked. Use archived results and clean output paths for a fully fresh study.

For a run detached from the chat/SSH session:

```bash
nohup setsid bin/python experiments/rl/run_extension.py >> experiments/results/rl/extension.log 2>&1 < /dev/null &
```

`finalize.py` is the detached completion auditor/report builder used for this run. It expects a runner PID in `results/rl/runner.pid`, can retry an incomplete launcher twice, validates saved experiment counts/correctness, generates reports, compiles the combined paper, and writes `experiments/COMPLETE.json` and `complete-project.tar.gz`. It does not supply an autonomous coding assistant if an unforeseen new implementation problem arises. The process was explicitly detached so the programmed tests do not require the laptop connection.

## Files

- `policy.py`: features and small actor/critic.
- `experiment.py`: actual measured online training and held-out replay.
- `controller.py`: frozen policy integration inside the pretrained runtime.
- `run_extension.py`: sequencing, availability checks, and resumable stages.
- `analyze.py`: training overhead, action fractions, regression rates, throughput, figures.
- `finalize.py`: full-study validation and automatic report/package generation.

Read `results/rl/design.json` for predeclared seeds, splits, and selection rules. The initial capture launcher was interrupted; its log is retained as `interrupted-capture.log`. The experiment used the clean rerun identified by `capture-complete.json`.

Dynamic expert movement and explicit multi-hop relays remain proposal stretch goals. No claim is made that RL beats NCCL or that history improves performance unless the measured held-out results show it.
