# autoresearch_mlx

Apple Silicon fork of [karpathy/autoresearch](https://github.com/karpathy/autoresearch), rewritten in native [MLX](https://github.com/ml-explore/mlx). The original requires an NVIDIA GPU. This fork runs on any Apple Silicon Mac using MLX instead of PyTorch, with `mx.compile` for fused Metal kernels and unified memory for zero-copy CPU/GPU sharing.

![teaser](progress.png)

*One day, frontier AI research used to be done by meat computers in between eating, sleeping, having other fun, and synchronizing once in a while using sound wave interconnect in the ritual of "group meeting". That era is long gone. Research is now entirely the domain of autonomous swarms of AI agents running across compute cluster megastructures in the skies. The agents claim that we are now in the 10,205th generation of the code base, in any case no one could tell if that's right or wrong as the "code" is now a self-modifying binary that has grown beyond human comprehension. This repo is the story of how it all began. -@karpathy, March 2026*.

The idea: give an AI agent a small but real LLM training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model. The training code here is a simplified single-GPU implementation of [nanochat](https://github.com/karpathy/nanochat). The core idea is that you're not touching any of the Python files like you normally would as a researcher. Instead, you are programming the `program.md` Markdown files that provide context to the AI agents and set up your autonomous research org. The default `program.md` in this repo is intentionally kept as a bare bones baseline, though it's obvious how one would iterate on it over time to find the "research org code" that achieves the fastest research progress, how you'd add more agents to the mix, etc. A bit more context on this project is here in this [tweet](https://x.com/karpathy/status/2029701092347630069).

## Quick start

**Requirements:** Apple Silicon Mac (M1/M2/M3/M4), Python 3.12+, [uv](https://docs.astral.sh/uv/).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
uv run prepare.py    # download data + train tokenizer (one-time, ~2 min)
uv run train.py      # run a 5-minute training experiment
```

## Running the agent

Simply spin up your Claude/Codex or whatever you want in this repo (and disable all permissions), then you can prompt something like:

```
Hi have a look at program.md and let's kick off a new experiment! let's do the setup first.
```

The `program.md` file is essentially a super lightweight "skill".

## Project structure

```
prepare.py      — constants, data prep + runtime utilities (do not modify)
train.py        — model, optimizer, training loop (agent modifies this)
program.md      — agent instructions
pyproject.toml  — dependencies
```

## MLX vs PyTorch MPS

The [miolini fork](https://github.com/miolini/autoresearch-macos) proved Apple Silicon viability by patching PyTorch to work on MPS. This fork replaces PyTorch entirely with MLX.

![Benchmark summary](benchmark_summary.png)

![Training loss and learning rate](benchmark_loss_and_lr.png)

Same 11.3M parameter Llama model, same AdamW optimizer, same data, same 5-minute budget on M2 Ultra. MLX is 31% faster in tokens/sec. Per-token convergence is identical — MLX just processes more tokens in the same time.

| Feature | PyTorch MPS | MLX |
|---------|-------------|-----|
| torch.compile | Disabled on MPS | mx.compile works |
| FlashAttention | Unavailable | mx.fast.scaled_dot_product_attention |
| Memory model | CUDA-style (.to()) | Unified (zero-copy) |
| Precision | fp16 ~20% speedup | bfloat16 native |

## Design choices

- **Single file to modify.** The agent only touches `train.py`. This keeps the scope manageable and diffs reviewable.
- **Fixed time budget.** Training always runs for exactly 5 minutes, regardless of your specific platform. This means you can expect approx 12 experiments/hour and approx 100 experiments while you sleep. There are two upsides of this design decision. First, this makes experiments directly comparable regardless of what the agent changes (model size, batch size, architecture, etc). Second, this means that autoresearch will find the most optimal model for your platform in that time budget. The downside is that your runs (and results) become not comparable to other people running on other compute platforms.
- **Self-contained.** No external dependencies beyond PyTorch and a few small packages. No distributed training, no complex configs. One GPU, one file, one metric.
- **Native MLX.** No PyTorch, no compatibility layers. Direct Metal compute via MLX's C++ runtime.

## Credits

- [Karpathy](https://github.com/karpathy/autoresearch) — the original `autoresearch` concept and training setup
- [Miolini](https://github.com/miolini/autoresearch-macos) — `autoresearch-macos` fork demonstrating Apple Silicon viability
- [Apple MLX](https://github.com/ml-explore/mlx) — the MLX framework

## License

MIT
