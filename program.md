# autoresearch_mlx

This is an experiment to have the LLM do its own research — on Apple Silicon using MLX.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with header row and baseline entry. Run the baseline first (`uv run train.py > run.log 2>&1`) and record the results.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on the GPU (Metal via MLX). The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the time budget.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          1.234567
training_seconds: 300.1
tok_s:            115000
peak_mem_gb:      9.6
num_steps:        950
num_params_M:     88.1
total_tokens_M:   312.3
```

You can extract the key metrics from the log file:

```
grep "^val_bpb:\|^peak_mem_gb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 9.6) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	1.234567	9.6	keep	baseline
b2c3d4e	1.210300	9.8	keep	increase LR to 0.04
c3d4e5f	1.250000	9.6	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^val_bpb:\|^peak_mem_gb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv
8. If val_bpb improved (lower), you "advance" the branch, keeping the git commit
9. If val_bpb is equal or worse, you git reset back to where you started

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

## Apple Silicon context

This machine runs MLX on Apple Silicon. The key difference from NVIDIA:
- **Massive unified memory** (64-192GB) shared between CPU and GPU — no PCIe copies, no separate VRAM
- **Fewer FLOPS** than NVIDIA — so favor memory-bound experiments over compute-bound ones

**Do NOT** try to match NVIDIA speed on the same experiment.
**DO** run experiments a 24GB NVIDIA card cannot fit.

Before each experiment ask:
1. Could a 24GB NVIDIA card run this? If yes → probably not our advantage
2. Does this exploit memory abundance? If yes → high-value experiment

### High-value experiment directions

**MoE architecture**: All experts resident in unified memory, only subset activated per token. Replace MLP with MoE MLP (top-k gated routing). Sweep experts, top-k, expert sizes.

**Large batch**: True large batches (not gradient accumulation). NVIDIA caps out at batch_size~32 for 125M model at seq_len=1024. We can do 128, 256, 512.

**Full precision**: Train at bfloat16 without quantizing to 4-bit just to fit. Compare precision vs model size tradeoffs.

**Long context**: KV caches eat VRAM. With 128GB+ we can push max_seq_len to 2048, 4096, 8192.

**Width vs depth**: Apple Silicon is memory-bandwidth-bound. Wider models (large dim, few layers) may beat deep narrow ones at fixed param count.

## MLX idioms

```python
# Compile the full training step for fused Metal kernels
@partial(mx.compile, inputs=state, outputs=state)
def train_step(x, y): ...

# Force eval for timing (MLX uses lazy evaluation)
mx.eval(state)

# Use fused ops
mx.fast.rms_norm(x, weight, eps)
mx.fast.scaled_dot_product_attention(q, k, v, scale=s, mask=m)
```
