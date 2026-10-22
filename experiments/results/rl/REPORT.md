# Optional RL scheduling extension: measured results

## What was trained

Only a small scheduling policy was trained; the Mixtral checkpoint was never trained or changed. This is one-step contextual actor-critic (a contextual bandit, gamma=0) with actual GPU communication latency rewards, not a simulator or a long-horizon placement agent. The actor selects among three valid backends: NCCL All-to-All(v), Birkhoff staging, and topology-aware staging. Choosing NCCL is allowed; a policy that learns to choose it does not establish a new communication algorithm.

State has 39 features: normalized 4x4 traffic, fitted directed transfer costs, three recent per-action completion EWMAs, total-volume scale, row/column skew, and density. The history ablation zeros the three state-history features and omits their collective feedback overhead at inference. The 39-to-32 tanh actor/critic has 1,412 parameters. A categorical policy with measured reward -log(latency_us), Adam learning rate 0.002, critic baseline, entropy weight 0.02, and gradient clipping trains online.

Three random seeds (11,23,47) and history/static variants each run 2,000 training steps on each of two GPU placements: 4,000 steps per agent and 24,000 actual measured training actions in total. Training includes real NCCL transfers. Reward includes metadata collection, inference/control coordination, planning, communication, and required recent-state feedback. Optimizer updates are outside individual reward timing; the total training wall-clock overhead below includes updates, buffer setup, synchronization, and sampled validation.

## Data separation

Routing matrices come from actual complete pretrained Mixtral forwards on WikiText text, including prefill and cached greedy decoding. Input trials 10,11,12 train; disjoint trials 20,21,22 test. These are also disjoint from core trials 0–4. Capture saves 4,224 actual dispatch/combine matrices: 2,112 train and 2,112 test. Communication replay uses FP16 sentinel payloads of exactly the recorded sizes; it does not replay expert computation. This preserves actual learned routing and transfer volume while allowing direct reward measurements. The separate full-model deployment below does execute the trained experts.

Frozen policies are evaluated only after both training placements complete. Each placement samples 200 held-out matrices stratified over three unseen input trials. The same matrices are tested against NCCL, Birkhoff, topology, and all six frozen agents, with randomized method order and three timed calls per condition. Every held-out condition is payload verified. The final reporting max-rank reduction is outside timing; policy-required state feedback is inside timing. The per-rank traffic metadata gather is charged to every backend.

## Training cost

| Variant | Seed | Steps | Total wall seconds |
|---|---|---|---|
| history | 11 | 4000 | 17.1 |
| history | 23 | 4000 | 16.9 |
| history | 47 | 4000 | 16.8 |
| static | 11 | 4000 | 15.9 |
| static | 23 | 4000 | 15.6 |
| static | 47 | 4000 | 15.8 |

![Measured training](training.png)

## Held-out communication performance

Benefits are geometric means of matched-matrix baseline time / policy time. Above one means faster. The regression column counts cases at least 5% slower than the stated baseline, using median timing. These are descriptive results across three held-out input sequences, not independent-day significance claims.

| Placement | Mode | Benefit vs NCCL | Benefit vs topology | Regress >5% vs NCCL | Regress >5% vs topology | NCCL action fraction | Decision us |
|---|---|---|---|---|---|---|---|
| best | birkhoff | 0.292x | 1.041x | 100.0% | 34.0% | 0.0% | 1.6 |
| best | nccl | 1.000x | 3.572x | 0.0% | 0.0% | 100.0% | 1.3 |
| best | rl_history_11 | 0.415x | 1.483x | 100.0% | 5.0% | 100.0% | 508.9 |
| best | rl_history_23 | 0.416x | 1.486x | 100.0% | 7.5% | 100.0% | 490.0 |
| best | rl_history_47 | 0.416x | 1.485x | 100.0% | 3.5% | 100.0% | 520.8 |
| best | rl_static_11 | 0.504x | 1.800x | 100.0% | 0.0% | 100.0% | 490.4 |
| best | rl_static_23 | 0.497x | 1.777x | 100.0% | 0.0% | 100.0% | 504.2 |
| best | rl_static_47 | 0.498x | 1.780x | 100.0% | 0.5% | 100.0% | 494.8 |
| best | topology | 0.280x | 1.000x | 100.0% | 0.0% | 0.0% | 1.7 |
| default | birkhoff | 0.348x | 1.107x | 100.0% | 29.0% | 0.0% | 1.6 |
| default | nccl | 1.000x | 3.179x | 0.0% | 0.0% | 100.0% | 1.4 |
| default | rl_history_11 | 0.452x | 1.435x | 100.0% | 4.0% | 100.0% | 528.6 |
| default | rl_history_23 | 0.459x | 1.460x | 100.0% | 1.0% | 100.0% | 525.3 |
| default | rl_history_47 | 0.458x | 1.455x | 100.0% | 3.5% | 100.0% | 525.5 |
| default | rl_static_11 | 0.535x | 1.701x | 100.0% | 1.0% | 100.0% | 529.8 |
| default | rl_static_23 | 0.535x | 1.700x | 100.0% | 1.0% | 100.0% | 523.0 |
| default | rl_static_47 | 0.542x | 1.724x | 100.0% | 1.0% | 100.0% | 524.4 |
| default | topology | 0.315x | 1.000x | 100.0% | 0.0% | 0.0% | 1.7 |

![Held-out speed](heldout-speedup.png)

## Actual pretrained-model policy deployment

Seed 11 was fixed in design.json before training, not selected from test performance. Both history and static policies execute in actual four-GPU pretrained Mixtral inference on held-out input trials 20–22 and mapping [4,7,6,5]. Full-model latency includes policy feature construction, CPU inference, action broadcast, state feedback when required, and chosen communication. Output/logit and greedy continuation checks use matched NCCL execution. This has 36 verified timing conditions: 27 prefill and nine cached decode sequences. Prompt processing and generated-token rates are distinct.

| Phase | Prompt tokens/GPU | Method | Latency ms | Aggregate tokens/s |
|---|---|---|---|---|
| prefill | 128 | nccl | 138.86 | 3687.2 |
| prefill | 128 | rl_history | 221.61 | 2310.4 |
| prefill | 128 | rl_static | 197.64 | 2590.6 |
| prefill | 512 | nccl | 253.94 | 8065.0 |
| prefill | 512 | rl_history | 306.60 | 6679.6 |
| prefill | 512 | rl_static | 296.22 | 6913.7 |
| prefill | 1024 | nccl | 449.68 | 9108.8 |
| prefill | 1024 | rl_history | 481.53 | 8506.3 |
| prefill | 1024 | rl_static | 470.32 | 8708.9 |
| decode | 128 | nccl | 3267.99 | 39.2 |
| decode | 128 | rl_history | 5377.26 | 23.8 |
| decode | 128 | rl_static | 4667.03 | 27.4 |

## Interpretation and limits

The policy may improve over the topology heuristic simply by selecting NCCL. Judge additional value against fixed NCCL and the static-state ablation after control overhead, not just against a slower staged backend. Reported action fractions expose this. Training loss alone is not a performance result. Even a policy that always chooses the fastest backend pays decision/coordination overhead; any measured regression is retained.

Both training and evaluation use a shared DGX-1 with no dedicated fabric reservation. Unseen inputs are held out, but placements are both present in training. The experiment does not test unseen hardware or generalize to other models. The action space does not include arbitrary schedules, relays, or expert migration. Captured per-layer matrices are correlated within input sequences. There is no claim that recent-state information has independent predictive value unless the measured history variant beats the static ablation on held-out tests.

Artifacts: agent-*.pt (CPU policy/optimizer checkpoints), training-*.json, trained-traces.json, evaluation-*.json, design.json, CSV tables and figures. Actual pretrained full-model policy samples and checks are in ../mixtral/rl-integration.json. The interrupted initial capture log is retained separately; the used capture was rerun cleanly and has capture-complete.json.

Policy-gradient implementation reference: [PyTorch categorical REINFORCE](https://docs.pytorch.org/docs/stable/distributions.html#score-function).
