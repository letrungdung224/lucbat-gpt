#!/usr/bin/env python3
"""
Round 2: tiny character-level GPT trained FROM SCRATCH on a COMBINED corpus:
Truyện Kiều (Nguyễn Du) + Lục Vân Tiên (Nguyễn Đình Chiểu) + ca dao (folk verses).
Goal: learn "how lục-bát folk verse works" instead of memorizing one book.
Pure PyTorch, CPU only, no pretrained anything.
Adapted from train_kieu.py (round 1). Round-1 artifacts are NOT touched:
separate logs (loss_log_v2.json, samples_v2.jsonl) and weights (kieu_gpt_v2.pt).
"""
import os, time, math, json
import torch
import torch.nn as nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(42)
torch.set_num_threads(2)

# ---------------- data ----------------
text = open(os.path.join(HERE, 'data', 'corpus_v2.txt'), encoding='utf-8').read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f"corpus: {len(text)} chars, vocab {vocab_size}", flush=True)

# ---------------- config ----------------
block_size = 256
batch_size = 16
n_layer = 5
n_head = 6
n_embd = 192
lr = 3e-3
max_steps = 6000
max_seconds = 5100          # ~85 min hard cap (task budget ~90 min)
log_every = 100
sample_steps = [500, 1000, 2000]
prompts = {"kieu_seed": "Trăm năm trong cõi người ta", "blank_seed": "\n"}

# ---------------- model (GPT from scratch) ----------------
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T))
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=0.8):
        for _ in range(n_new):
            logits, _ = self(idx[:, -block_size:])
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

model = GPT()
n_params = sum(p.numel() for p in model.parameters())
print(f"model params: {n_params:,}", flush=True)
meta = {"corpus_chars": len(text), "vocab_size": vocab_size, "params": n_params,
        "n_layer": n_layer, "n_head": n_head, "n_embd": n_embd,
        "block_size": block_size, "batch_size": batch_size, "lr": lr,
        "max_steps": max_steps, "max_seconds": max_seconds}
with open(os.path.join(HERE, 'train_v2_meta.json'), 'w') as f:
    json.dump(meta, f, indent=1)

def get_batch():
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y

def sample(step):
    model.eval()
    for tag, prompt in prompts.items():
        torch.manual_seed(1234)  # same sampling seed at every stage for fair comparison
        ctx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)
        out = model.generate(ctx, 300, temperature=0.8)[0].tolist()
        gen = ''.join(itos[i] for i in out[len(prompt):])
        rec = {"step": step, "seed": tag, "sample": gen}
        with open(os.path.join(HERE, 'samples_v2.jsonl'), 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"--- SAMPLE @ step {step} [{tag}] ---\n{gen}\n---", flush=True)
    model.train()
    torch.save(model.state_dict(), os.path.join(HERE, 'kieu_gpt_v2.pt'))

# ---------------- train ----------------
opt = torch.optim.AdamW(model.parameters(), lr=lr)
loss_log = []
sample(0)  # untrained babble, both seeds
t0 = time.time()
step = 0
loss = None
model.train()
while step < max_steps and (time.time() - t0) < max_seconds:
    step += 1
    if step < 100:
        cur_lr = lr * step / 100
    else:
        p = (step - 100) / max(1, max_steps - 100)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
    for g in opt.param_groups:
        g['lr'] = cur_lr
    x, y = get_batch()
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % log_every == 0 or step == 1:
        el = time.time() - t0
        loss_log.append((step, round(loss.item(), 4), round(el, 1)))
        print(f"step {step:5d}  loss {loss.item():.4f}  elapsed {el/60:.1f} min", flush=True)
        with open(os.path.join(HERE, 'loss_log_v2.json'), 'w') as f:
            json.dump(loss_log, f)
    if step in sample_steps:
        sample(step)

sample(step)  # final samples at whatever step we reached
torch.save(model.state_dict(), os.path.join(HERE, 'kieu_gpt_v2.pt'))
chars_seen = step * batch_size * block_size
print(f"DONE steps={step} params={n_params} wall={(time.time()-t0)/60:.1f} min "
      f"final_loss={loss.item():.4f} epochs={chars_seen/len(text):.1f}", flush=True)
