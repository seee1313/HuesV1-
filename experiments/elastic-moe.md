# Elastic MoE: fixed-budget transfer experiment

Research protocol, not a change to the default router. The question is whether
reallocating **physical FFNs** between Cortex layers beats ordinary Hues V2.2
Top-P at fixed parameter and training-token budgets. Beating a dense model alone
does not establish that.

**Decision: keep experimental. Do not promote to V2.5.** The mechanics work;
the ranking policy did not pass the five-start screen. The dense BaselineGPT
had the lowest test PPL on every `tiny` start. [Per-run measurements](elastic-moe.csv)
include the individual phase losses, timings, accepted events, final topology,
physical FFN counts and standard benchmark scores. The [transfer log](elastic-transfers.csv)
records all 48 opportunities, including skips and vetoes. Both CSVs cover the
original 24 runs, **not** the subsequent seed-0 repeatability checks below.
No weights or source text are included.

## Results: paired `tiny` screen

20 fresh CPU runs; 384 updates each. Hues has 1,061,686 parameters (697,270
nominal active); BaselineGPT has 658,656. Each domain contributes 9,216 held-out
targets. Lower PPL is better. Rates are tokens/second; train rates pool
tokens and elapsed seconds, generation uses the median across starts.

| Arm | RU PPL | Rust PPL | Macro PPL | EPT | Train | Generate | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2.2 static | 44.68 | 192.85 | 92.82 | 1.157 | 3,454 | 96.8 | — |
| Elastic | 42.49 | 192.84 | 90.52 | 1.141 | 3,262 | 95.5 | 16/20 |
| Random transfers | 42.66 | 192.78 | 90.69 | 1.137 | 3,292 | 94.2 | 15/20 |
| BaselineGPT | 36.86 | 156.35 | 75.91 | — | 6,630 | 325.3 | — |

| Init | Static | Elastic | Random | Dense | Elastic vs static | Elastic banks (start 6/6/6) |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 92.96 | 90.19 | 89.81 | 78.82 | −2.98% | 8/5/5 |
| 1 | 99.94 | 93.97 | 94.86 | 79.29 | −5.97% | 5/9/4 |
| 2 | 93.13 | 91.05 | 92.48 | 75.67 | −2.23% | 4/6/8 |
| 3 | 90.11 | 88.32 | 87.97 | 72.69 | −1.99% | 7/6/5 |
| 4 | 88.39 | 89.19 | 88.51 | 73.32 | +0.91% | 3/7/8 |

* **4/5 vs static, 2/5 vs random.** Macro PPL fell 2.48% vs static and just
  0.18% vs random. Approximate 95% paired t intervals, calculated on log PPL
  differences then transformed back, are [−5.49%, +0.63%] and [−1.42%, +1.07%].
  These five starts vary initialization, not the corpus or its order. Both
  intervals include zero. This is not evidence that the two methods are equal.
* The improvement vs static came almost entirely from Russian (−4.89% PPL;
  Rust −0.006%). Old-domain NLL changed by −0.08221 (RU) and +0.00129 (Rust)
  for Elastic vs −0.08114 and +0.00080 for static. Replay already largely
  prevented forgetting. Extra training time was 5.90%; EPT fell 1.36%.
* Elastic committed six Merge + Split and ten Prune + Spawn transfers. Four
  opportunities lacked an eligible pair. The random arm skipped four and the
  dev gate vetoed one. The gate checks immediate damage, **not** future gains.
  Early eligible choices were sometimes so limited that the two policies made
  identical edits. Random still uses the same data-fitted subroutes and gate.
* All ten pruned FFNs had zero hits in the calibration window. Yet the number
  of physical FFNs with zero hits on the **final test** averaged 6.4 of 18 for
  Elastic vs 6.0 for static. We did not demonstrate less unused capacity. A
  silent FFN on these windows is not necessarily a permanently dead expert.
* BaselineGPT beat all Hues variants on each start. Elastic needed 2.03× as
  much training time and finished with 19.25% higher PPL than the dense arm.

### Can one seed be reproduced exactly?

Not reliably with the two-thread setup. After the series, we rechecked seed 0
on the same machine with the final CLI. The data digest, tokenizer, schedule
and initial NLLs matched. The sign of the paired result nevertheless flipped:

| `tiny`, seed 0 | Static PPL | Elastic PPL | Elastic vs static | Elastic banks |
|---|---:|---:|---:|---|
| Original, 2 threads | 92.958 | 90.189 | −2.98% | 8/5/5 |
| Elastic alone, 2 threads | — | 90.246 | — | 8/5/5 |
| Static then Elastic, 2 threads | 88.206 | 90.189 | +2.25% | 8/5/5 |
| Static then Elastic, 1 thread, twice | 93.355 | 90.184 | −3.40% | 4/9/5 |

In the two-thread pair, the Elastic phase losses, transfers and test hit
counts matched exactly. Static RU NLL differed by only 0.0000005 at the end of
phase one, then by 0.10135 at the end of phase three. The specific source of
the drift is unknown. The two single-thread processes matched on every
non-timing measurement. They used `--seeds 0 --arms static elastic --threads 1
--no-suite` and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
These are repeatability diagnostics, not new seeds. We did not replace any
original scores. The paired intervals describe the observed runs, not a
separate estimate of within-seed variation.

### Standard repository benchmarks (`tiny`, same final models)

| Arm | RU PPL / BPB | RU pairs | Rust PPL / BPB | Rust pairs | Rust structure |
|---|---:|---:|---:|---:|---:|
| V2.2 static | 44.38 / 2.361 | 45.0% | 202.21 / 4.159 | 52.50% | 4/40 |
| Elastic | 42.27 / 2.331 | 47.5% | 203.89 / 4.166 | 53.75% | 1/40 |
| Random transfers | 42.49 / 2.334 | 47.5% | 201.88 / 4.158 | 51.25% | 0/40 |
| BaselineGPT | 37.94 / 2.264 | 45.0% | 160.51 / 3.978 | 49.38% | 25/40 |

These are different texts from the primary endpoint. Each start scores the
same 40 Russian and 32 Rust pairs and eight completions. `rustc` was unavailable;
structural balance is **not** compilation or correctness. None of the four arms
hit a Russian generation keyword in 30 attempts. The models are undertrained;
PPL here measures early learning, not conversational or coding proficiency.

## Exploratory `small` run: one additional initialization (11)

After the failed screen we ran all four arms once at 42,977,798 Hues parameters
(16,895,494 nominal active) versus 17,308,800 dense. Same schedule and target
count, **not** a confirmation run. The vocabulary changed from 512 to 8,192;
compare PPL **within** each preset, never between them. The two tokenizers
also encode different amounts of source text in the same token budget.

| Arm | RU PPL | Rust PPL | Macro PPL | EPT | Train | Generate | Zero-hit FFNs (of 72) |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2.2 static | 735.80 | 658.28 | 695.96 | 1.301 | 684 | 44.1 | 37 |
| Elastic | 765.35 | 658.02 | 709.66 | 1.304 | 666 | 47.4 | 36 |
| Random transfers | 777.57 | 646.49 | 709.01 | 1.265 | 701 | 48.8 | 27 |
| BaselineGPT | 554.69 | 573.75 | 564.14 | — | 918 | 84.5 | — |

All four directed moves passed the instantaneous dev gate, changing the six
banks from 12 each to 11/12/13/12/13/11. Final Elastic PPL was **1.97% higher**
than static, 0.09% higher than random and 25.79% higher than dense. Extra
forgetting vs static was +0.03803 nats on Russian and −0.01425 on Rust.
Training time rose 2.63% vs static. One seed cannot establish a scaling trend.

### Did the new experts stay active?

This is a post-hoc diagnostic, not a criterion chosen to rescue the result.
On the final test, 13 of 16 new Elastic FFNs on `tiny` received tokens, but
only 12 of 16 parent/child pairs had traffic on **both** branches. Random
transfers had 14/15 active children and 13/15 active pairs. On `small` the
first directed split divided 1,536 calibration tokens evenly. By the final
18,432 test targets, **neither branch received a single token**. The router
can stop selecting the original logical slot altogether. A balanced split at
one point during training does not guarantee lasting work for either child.

The transfer CSV uses zero-based layer, slot and physical FFN indices.
`parent_tokens` counts the whole slot during calibration; `child_tokens` is
its proposed subset. The final test columns refer to the remapped indices
after all edits. They can be reconstructed by removing each committed donor
from its original layer and appending each child to its receiving bank, then
reading the final `test_ffn_hits` in the run CSV (`/` separates layers).
Blank values are not measurements of zero.

### Interpretation and next test

The random arm keeps data-dependent eligibility, fitting and the dev veto.
It controls the **ranking** policy, not whether every structural change is
useful. Extra training after an edit can alter routing, and resetting moments
on replaced projections may itself affect learning. These runs cannot isolate
Split from Merge or Spawn from Prune. The models were trained from scratch for
only 147,456 targets apiece, with a single domain order. This does not test
a mature 500M checkpoint or autonomous lifelong learning.

A follow-up should start from warmed-up checkpoints and require load to persist
across several windows. Compare each proposal to an unchanged copy after the
same short replay, using disjoint dev data, before committing. Include a
moment-reset-only control, fresh seeds and reversed domain order. Do not tune
or certify that follow-up on these test windows.

## Decision rule set before the paired runs

* Primary endpoint: mean of final Russian and Rust test next-token NLL (nats per
  target), then average across initialization seeds and exponentiate (macro PPL).
* Screen on `tiny`, seeds 0–4: at least 1% lower macro PPL than static, strictly
  lower on every paired seed, and lower on average than random transfers.
* For each transition, mean extra forgetting vs static must be at most 0.01
  nats/target. Forgetting is the change in the previous domain's test NLL while
  training the next domain, including replay. Negative means improvement.
* Allow at most 15% extra total training time including calibration and gate
  forwards, and 5% more mean physical routed FFNs per token (EPT) vs static.
* A pass warrants independent confirmation on `small`, not a version bump on
  `tiny` alone. No best-seed or best-phase checkpoint selection. A miss is a
  negative or inconclusive result for this policy, not a proof against elasticity.

## Protocol

Use the same packed windows and order for all runs. Reset the initialization
seed before each arm. Train Russian → Rust → Russian, 128 steps per phase,
4 × 96 targets per step (147,456 targets/run). From phase two onward each batch
contains three current-domain windows and one drawn from the preceding phase's
actual training windows. All arms use CPU FP32, APOLLO rank 16, warm up over ten
steps then constant LR (0.002 tiny; 0.0008 small), norm clip 1. Hues uses
`top_p=0.4`, domain tag supervision, two training stem loops, and MTP every
third step. The dense arm uses `BaselineConfig.from_hues_config(match="active")`;
this matches nominal active parameters approximately, not FLOPs or latency.
Hues' nominal count assumes two routed experts; EPT is the measured mean
number of physical routed FFNs per token per layer during training. The three
Hues arms had identical initial test losses for each seed. Arm order rotates
between seeds.

1. **Static:** ordinary V2.2, identical replay, no structural changes.
2. **Elastic:** propose one cross-layer transfer at each of four points.
3. **Random:** same operations, eligibility, fitting and gate, but randomly
   choose the parent, donor and survivor instead of ranking them.
4. **BaselineGPT:** train the repository's dense transformer from scratch.

At 1/2 of phase one and 3/4 of phase two try Merge + Split. At 1/4 of phases
two and three try Prune + Spawn. These are scheduled opportunities, **not** a
learned domain detector. Fit only on the preceding four training batches. Reject
if any previously seen domain's independent dev NLL worsens by more than 0.005
nats/target or is non-finite. Do not use test examples for adaptation. No extra
gradient steps or free growth. Test after each phase. Also run the repository's
standard Russian and Rust suites at the end.

## What changes in a transfer?

`top_p` still operates over the original logical slots. Removing even an
*unselected* row can shrink the nucleus after renormalization: with probabilities
`(.399, .301, .290, .010)` and `p=.4`, the first two rows receive weights `.57`
and `.43`. Removing the last row makes the first alone sufficient. We instead
keep the addresses and change their destinations **after** nucleus selection.
Co-selected slots that map to the same FFN sum their weights before dispatch.
This preserves the local routing decision for unchanged inputs, not necessarily
the model output or the decisions in later layers.

`hues_v2.elastic` uses a single calibration pass to collect the input to each
MoE, the selected mixing weights `w`, and next-token loss `L`. Among untouched
slots with at least 32 hits, the target maximizes `sum(w * L)` over tokens. The
source is in a **different** layer. Rank candidates there by increasing
`sum(w * ||expert(x)||₂)` and choose the closest replacement on the dropped
expert's traffic by squared error of the weighted contribution. Zero traffic
is not proof that the expert is useless; the dev veto and its coverage matter.

* **Merge:** both addresses must have at least eight hits. Redirect the weaker
  one, fitting a ridge correction to the survivor's down projection to approximate
  their original joint output. **Split:** duplicate the target FFN and partition
  its routed inputs along their leading principal direction. One child per
  token; at birth both compute the original function. This is a split of traffic,
  **not** a halving of hidden width.
* **Prune:** remove the physical FFN and redirect its address without refitting
  the survivor. **Spawn:** fit the new subroute in the direction of covariance
  between local activations and prediction loss. Use an SVD basis of the new
  branch's inputs for fresh gate/up matrices; fit its down projection to imitate
  the original parent on that traffic. This does not give the expert knowledge
  of the domain for free. Subsequent training specializes it.

Each transfer removes one full-width `SwiGLU` and adds one in another layer.
The resulting banks can have different sizes. Trainable parameter count is
constant; the maps add small non-trainable buffers and execution overhead. A
slot cannot be edited twice in this pilot. `expert_load_ema` and router counts
refer to logical slots; `last_experts_per_token` and the test hooks count
physical work. EPT excludes the always-on shared expert.

`hues_v2.sleep.run_elastic_phase` is a separate opt-in step **after** replay.
It temporarily mounts just the two candidate banks, evaluates each domain, and
restores the previous modules on veto or evaluation error. No optimizer step or
Titans write happens during selection. Commit keeps existing parameter objects
and optimizer moments except for the replaced FFN and refitted down projection.
Model checkpoints carry the physical sizes, logical sizes and maps. Legacy
checkpoints do not require the new metadata.

The benchmark uses a fixed replay schedule, **not** random SQLite archive draws
or online Titans updates. For a manual sleep experiment, first run
`SleepConsolidator.run_sleep_cycle(..., allow_growth=False)`. Only after a
successful replay, call `run_elastic_phase(model, sleeper.optimizer, recent,
held_out, "merge_split")`. `recent` is a batch of training token sequences;
`held_out` maps each seen domain to its own independent batch. Each row must
include the target token; right-pad with zero if needed. Do not use the same
chat episodes as the validation set. This is not enabled by `/sleep`. The
legacy expert/Engram growth path stays off for a model with elastic maps.

In a separate integration check, five replay steps on ten synthetic episodes
with a frozen Stem were followed by Prune + Spawn (6/6/6 → 5/7/6) without
changing Titans fast weights. After 200 APOLLO steps on four Russian Q&A
examples, next-token CE on those same examples fell from 6.092 to 0.046.
Both cached greedy and speculative decoding reproduced all four answers
through EOS. This is a memorization check, **not** a held-out benchmark.

## Reproduction

Install `requirements.txt` and use Python 3.11 + PyTorch 2.6.0 for the closest
match. The smoke fixture requires no downloads:

```sh
python -m hues_v2.bench_elastic --seeds 91 --steps-per-phase 8 --seq-len 64 --no-suite
```

The measurement uses data outside the checkout. Only source text is read;
neither archive is extracted or executed. From the repository root:

```sh
mkdir -p /tmp/hues-elastic
curl -fLsS https://codeload.github.com/UniversalDependencies/UD_Russian-GSD/zip/27975702bf9507f0a244007f47345239a2d39c2f -o /tmp/hues-elastic/ru.zip
curl -fLsS https://codeload.github.com/tokio-rs/tokio/zip/ec4b1d7215a3e1e91797ad3fb6ba0f7c7f3d2566 -o /tmp/hues-elastic/rust.zip
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m hues_v2.bench_elastic --data-dir /tmp/hues-elastic --preset tiny \
    --steps-per-phase 128 --seq-len 96 --seeds 0 1 2 3 4 --threads 2 \
    --json-out /tmp/hues-elastic/tiny.json
python -m hues_v2.bench_elastic --data-dir /tmp/hues-elastic --preset small \
    --steps-per-phase 128 --seq-len 96 --seeds 11 --threads 2 \
    --json-out /tmp/hues-elastic/small.json
```

* [UD Russian GSD r2.16](https://github.com/UniversalDependencies/UD_Russian-GSD/tree/27975702bf9507f0a244007f47345239a2d39c2f),
  CC BY-SA 4.0: only `# text` from the official train/dev/test splits.
* [Tokio 1.44.2](https://github.com/tokio-rs/tokio/tree/ec4b1d7215a3e1e91797ad3fb6ba0f7c7f3d2566),
  Tokio Contributors, MIT: `.rs` files in `tokio/src/`, including comments.
  SHA-256 of the relative path modulo 10 chooses test (0), dev (1) or train
  (2–9). This is file-level separation, not a guarantee against similar idioms.
* Deduplicate normalized documents, filter exact benchmark texts, minimal pairs
  and prompts as substrings, then fit Byte BPE **only on train**. Never pack
  across splits or domains; deduplicate exact windows. Sampling seed 178.
  Cleaned source digest `6bba621a4246925a8a2d44bdc9de65dec675fa4b4fb8f86291c21ac82d2d1781`;
  3,843 Russian sentences and 286 Rust files for training. Use 16 dev windows
  per domain for gating, 96 separate test windows per domain for measurement.
  Tokenizer signatures: `b8cce55cd8af5827` (`tiny`, 512 IDs) and
  `9bf91d587f15f1ca` (`small`, 8,192 IDs).
* Training throughput includes the structural phase and excludes data prep,
  reporting and test passes. Generation speed: median of three calls after one
  warm-up, 24 prompt + 24 new tokens, greedy cached decoding without speculation,
  including prefill. Timings depend on hardware. Standard suite PPL and pairs
  are separate secondary measures, never combined into the primary endpoint.
