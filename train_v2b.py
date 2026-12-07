#!/usr/bin/env python3
"""
Round 2, segment 2: continuation of train_v2.py after the first segment's
process was killed by a service restart at ~step 1,400 (last saved weights:
step 1,000 in kieu_gpt_v2.pt). Resumes from those weights with a fresh
AdamW and a lower LR peak (2e-3). Total-step numbering continues from 1,000.
Logs: loss_log_v2b.json; samples appended to samples_v2.jsonl (segment=2).
"""
import os, time, math, json
import torch
import torch.nn as nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(123)
torch.set_num_threads(2)

text = open(os.path.join(HERE, 'data', 'corpus_v2.txt'), encoding='utf-8').read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f"corpus: {len(text)} chars, vocab {vocab_size}", flush=True)

block_size = 256
batch_size = 16
n_layer = 5
n_head = 6
n_embd = 192
lr = 2e-3
base_step = 1000
max_steps = 2000            # local steps -> total up to 3000
max_seconds = 3060          # ~51 min cap; total training ~36 + ~51 = ~87 min
log_every = 100
sample_local_steps = [500, 1000, 2000]
prompts = {"kieu_seed": "Trăm năm trong cõi người ta", "blank_seed": "\n"}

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
sd = torch.load(os.path.join(HERE, 'kieu_gpt_v2.pt'), map_location='cpu')
model.load_state_dict(sd)
n_params = sum(p.numel() for p in model.parameters())
print(f"model params: {n_params:,}; resumed from step {base_step} weights", flush=True)

def get_batch():
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y

def sample(total_step):
    model.eval()
    for tag, prompt in prompts.items():
        torch.manual_seed(1234)
        ctx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)
        out = model.generate(ctx, 300, temperature=0.8)[0].tolist()
        gen = ''.join(itos[i] for i in out[len(prompt):])
        rec = {"step": total_step, "seed": tag, "segment": 2, "sample": gen}
        with open(os.path.join(HERE, 'samples_v2.jsonl'), 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"--- SAMPLE @ total step {total_step} [{tag}] ---\n{gen}\n---", flush=True)
    model.train()
    torch.save(model.state_dict(), os.path.join(HERE, 'kieu_gpt_v2.pt'))

opt = torch.optim.AdamW(model.parameters(), lr=lr)
loss_log = []
t0 = time.time()
step = 0
loss = None
model.train()
while step < max_steps and (time.time() - t0) < max_seconds:
    step += 1
    total = base_step + step
    if step < 50:
        cur_lr = lr * step / 50
    else:
        p = (step - 50) / max(1, max_steps - 50)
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
        loss_log.append((total, round(loss.item(), 4), round(el, 1)))
        print(f"total step {total:5d}  loss {loss.item():.4f}  seg2 elapsed {el/60:.1f} min", flush=True)
        with open(os.path.join(HERE, 'loss_log_v2b.json'), 'w') as f:
            json.dump(loss_log, f)
    if step in sample_local_steps:
        sample(total)

total = base_step + step
sample(total)
torch.save(model.state_dict(), os.path.join(HERE, 'kieu_gpt_v2.pt'))
chars_seen = total * batch_size * block_size
print(f"DONE total_steps={total} params={n_params} seg2_wall={(time.time()-t0)/60:.1f} min "
      f"final_loss={loss.item():.4f} epochs={chars_seen/len(text):.1f}", flush=True)
