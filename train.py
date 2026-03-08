"""
Autoresearch pretraining script — MLX / Apple Silicon edition.
Llama-style transformer trained with mx.compile for fused Metal kernels.
Usage: python train.py
"""

import math
import time
import json
import os
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers
import mlx.utils

# ---------------------------------------------------------------------------
# Model config (Llama-style)
# ---------------------------------------------------------------------------

config = dict(
    dim=768,
    n_layers=12,
    n_heads=12,
    n_kv_heads=4,          # GQA: fewer KV heads saves memory
    vocab_size=8192,       # MUST match tokenizer (rustbpe 8192)
    max_seq_len=1024,
    mlp_hidden=2048,       # ~2.67x dim for SwiGLU
    rope_theta=10000.0,
    norm_eps=1e-5,
)

# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, rope_theta):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_theta)

    def __call__(self, x, mask=None):
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q)
        k = self.rope(k)
        if self.n_rep > 1:
            k = mx.repeat(k, self.n_rep, axis=1)
            v = mx.repeat(v, self.n_rep, axis=1)
        output = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        output = output.transpose(0, 2, 1, 3).reshape(B, T, -1)
        return self.o_proj(output)


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = Attention(cfg["dim"], cfg["n_heads"], cfg["n_kv_heads"], cfg["rope_theta"])
        self.mlp = MLP(cfg["dim"], cfg["mlp_hidden"])
        self.attention_norm = RMSNorm(cfg["dim"], cfg["norm_eps"])
        self.mlp_norm = RMSNorm(cfg["dim"], cfg["norm_eps"])

    def __call__(self, x, mask=None):
        x = x + self.attention(self.attention_norm(x), mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["dim"])
        self.layers = [TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        self.norm = RMSNorm(cfg["dim"], cfg["norm_eps"])
        self.lm_head = nn.Linear(cfg["dim"], cfg["vocab_size"], bias=False)

    def __call__(self, tokens):
        x = self.embed_tokens(tokens)
        T = tokens.shape[1]
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T).astype(x.dtype)
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)
        return self.lm_head(x)

    def count_params(self):
        return sum(p.size for _, p in mlx.utils.tree_flatten(self.parameters()))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train():
    from prepare import detect_apple_silicon, get_batch, evaluate_bpb, Tokenizer, TIME_BUDGET

    platform = detect_apple_silicon()
    print(f"Platform: {platform['chip']} | Memory: {platform['memory_gb']:.0f}GB")

    model = Transformer(config)
    mx.eval(model.parameters())
    n_params = model.count_params()
    print(f"Model: {n_params / 1e6:.1f}M parameters")

    # Optimizer: cosine-decayed AdamW
    num_steps = 1000  # estimate, will be capped by time
    lr_schedule = mlx.optimizers.cosine_decay(3e-4, num_steps)
    optimizer = mlx.optimizers.AdamW(
        learning_rate=lr_schedule,
        betas=[0.9, 0.95],
        weight_decay=0.1,
    )

    # Loss function — nn.value_and_grad handles the model arg internally
    def loss_fn(x, y):
        logits = model(x)
        return mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), y))

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    # Compiled training step with explicit state tracking
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x, y):
        loss, grads = loss_and_grad_fn(x, y)
        optimizer.update(model, grads)
        return loss

    # Training config
    batch_size = 32
    seq_len = config["max_seq_len"]
    time_budget = TIME_BUDGET  # 300 seconds

    # Warmup: compile the training step (first call triggers Metal kernel compilation)
    print("Compiling training step...")
    x, y = get_batch("train", batch_size, seq_len)
    loss = train_step(x, y)
    mx.eval(state)
    print(f"Compilation done. Starting timed training.\n")

    step = 0
    tokens_seen = 0
    start_time = time.time()

    while True:
        elapsed = time.time() - start_time
        if elapsed >= time_budget:
            break

        x, y = get_batch("train", batch_size, seq_len)
        loss = train_step(x, y)
        mx.eval(state)

        tokens_seen += batch_size * seq_len
        step += 1

        if step % 10 == 0:
            tok_s = tokens_seen / (time.time() - start_time)
            print(f"step {step:5d} | loss {loss.item():.4f} | {tok_s:.0f} tok/s | {elapsed:.0f}s/{time_budget}s")

    # Evaluate
    total_time = time.time() - start_time
    tokenizer = Tokenizer.from_directory()
    val_bpb = evaluate_bpb(model, tokenizer, batch_size=16)
    tok_s = tokens_seen / total_time
    peak_mem_gb = mx.metal.get_peak_memory() / (1024 ** 3)

    print(f"\n---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_time:.1f}")
    print(f"tok_s:            {tok_s:.0f}")
    print(f"peak_mem_gb:      {peak_mem_gb:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {n_params / 1e6:.1f}")
    print(f"total_tokens_M:   {tokens_seen / 1e6:.1f}")

    # Save model in Llama-compatible format (safetensors + config.json)
    run_id = int(time.time())
    save_dir = f"experiments/{run_id}"
    os.makedirs(save_dir, exist_ok=True)

    model.save_weights(f"{save_dir}/model.safetensors")

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump({
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": config["dim"],
            "intermediate_size": config["mlp_hidden"],
            "num_hidden_layers": config["n_layers"],
            "num_attention_heads": config["n_heads"],
            "num_key_value_heads": config["n_kv_heads"],
            "vocab_size": config["vocab_size"],
            "max_position_embeddings": config["max_seq_len"],
            "rms_norm_eps": config["norm_eps"],
            "rope_theta": config["rope_theta"],
        }, f, indent=2)

    # Log experiment to JSONL
    with open("experiments/log.jsonl", "a") as f:
        f.write(json.dumps({
            "run_id": run_id,
            "val_bpb": round(val_bpb, 4),
            "train_loss": round(loss.item(), 4),
            "tokens_per_sec": round(tok_s),
            "total_tokens": tokens_seen,
            "model_params": n_params,
            "steps": step,
            "config": config,
            "platform": platform["chip"],
            "memory_gb": platform["memory_gb"],
        }) + "\n")

    print(f"Model saved to {save_dir}/")


if __name__ == "__main__":
    train()
