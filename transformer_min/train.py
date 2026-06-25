"""Train the minimal Transformer on a synthetic sequence-copy task.

The copy task is the canonical sanity check for sequence-transduction models:
the target sequence equals the source sequence. A model relying *entirely on
attention* (no recurrence, no convolution) must learn to route information from
each source position to the matching output position. Near-perfect accuracy is
direct evidence the paper's architecture learns seq2seq end-to-end.

Uses the paper's training recipe: Adam with beta=(0.9, 0.98), eps=1e-9, the
Noam warmup learning-rate schedule (Sec 5.3, Eq. 3), and label smoothing
eps=0.1 (Sec 5.4).
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn

from model import Transformer, subsequent_mask

PAD = 0
START = 1


def data_gen(vocab, batch, n_batches, seq_len, device, seed=0):
    """Generate random copy-task batches. Token 0=pad, 1=start; symbols in [2,vocab)."""
    g = torch.Generator().manual_seed(seed)
    for _ in range(n_batches):
        data = torch.randint(2, vocab, (batch, seq_len), generator=g)
        src = data.clone()
        # decoder input is the target shifted right, prefixed with START
        tgt_in = torch.cat([torch.full((batch, 1), START), data[:, :-1]], dim=1)
        tgt_out = data.clone()
        yield (src.to(device), tgt_in.to(device), tgt_out.to(device))


def make_masks(src, tgt_in):
    src_mask = (src != PAD).unsqueeze(1)  # (b,1,src_len)
    tgt_pad = (tgt_in != PAD).unsqueeze(1)
    tgt_mask = tgt_pad & subsequent_mask(tgt_in.size(1)).bool().to(tgt_in.device)
    return src_mask, tgt_mask


class NoamOpt:
    """Noam learning-rate schedule (Sec 5.3, Eq. 3)."""

    def __init__(self, model_size, warmup, optimizer, factor=1.0):
        self.optimizer = optimizer
        self.model_size = model_size
        self.warmup = warmup
        self.factor = factor
        self._step = 0

    def step(self):
        self._step += 1
        lr = self.factor * (
            self.model_size ** -0.5
            * min(self._step ** -0.5, self._step * self.warmup ** -1.5)
        )
        for p in self.optimizer.param_groups:
            p["lr"] = lr
        self.optimizer.step()
        return lr


class LabelSmoothing(nn.Module):
    """Label smoothing eps=0.1 (Sec 5.4) via KL divergence."""

    def __init__(self, vocab, padding_idx, smoothing=0.1):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.vocab = vocab

    def forward(self, logits, target):
        logp = torch.log_softmax(logits, dim=-1)
        true = torch.zeros_like(logp)
        true.fill_(self.smoothing / (self.vocab - 2))
        true.scatter_(1, target.unsqueeze(1), self.confidence)
        true[:, self.padding_idx] = 0
        mask = (target == self.padding_idx).unsqueeze(1)
        true = true.masked_fill(mask, 0.0)
        return self.criterion(logp, true)


@torch.no_grad()
def greedy_decode(model, src, src_mask, max_len, device):
    mem = model.encode(src, src_mask)
    ys = torch.full((src.size(0), 1), START, dtype=torch.long, device=device)
    for _ in range(max_len):
        tgt_mask = subsequent_mask(ys.size(1)).bool().to(device)
        out = model.decode(ys, mem, src_mask, tgt_mask)
        prob = model.generator(out[:, -1])
        nxt = prob.argmax(-1, keepdim=True)
        ys = torch.cat([ys, nxt], dim=1)
    return ys[:, 1:]  # drop START


@torch.no_grad()
def evaluate(model, vocab, seq_len, device, n_batches=20, batch=64, seed=12345):
    model.eval()
    tok_correct = tok_total = seq_correct = seq_total = 0
    for src, _, tgt_out in data_gen(vocab, batch, n_batches, seq_len, device, seed):
        src_mask = (src != PAD).unsqueeze(1)
        pred = greedy_decode(model, src, src_mask, seq_len, device)
        match = pred.eq(tgt_out)
        tok_correct += match.sum().item()
        tok_total += tgt_out.numel()
        seq_correct += match.all(dim=1).sum().item()
        seq_total += tgt_out.size(0)
    return tok_correct / tok_total, seq_correct / seq_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=10)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps-per-epoch", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--artifacts", default=".openresearch/artifacts")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  args={vars(args)}", flush=True)

    model = Transformer(
        args.vocab, args.d_model, args.n_heads, args.d_ff, args.n_layers, args.dropout
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters={n_params:,}", flush=True)

    criterion = LabelSmoothing(args.vocab, PAD, smoothing=0.1).to(device)
    base_opt = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    opt = NoamOpt(args.d_model, args.warmup, base_opt)

    os.makedirs(args.artifacts, exist_ok=True)
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss = tot_tok = 0
        last_lr = 0.0
        for src, tgt_in, tgt_out in data_gen(
            args.vocab, args.batch, args.steps_per_epoch, args.seq_len, device,
            seed=args.seed * 100000 + epoch
        ):
            src_mask, tgt_mask = make_masks(src, tgt_in)
            logits = model(src, tgt_in, src_mask, tgt_mask)
            ntok = (tgt_out != PAD).sum().item()
            loss = criterion(logits.view(-1, args.vocab), tgt_out.view(-1)) / ntok
            base_opt.zero_grad()
            loss.backward()
            last_lr = opt.step()
            tot_loss += loss.item() * ntok
            tot_tok += ntok
        tok_acc, seq_acc = evaluate(model, args.vocab, args.seq_len, device)
        train_loss = tot_loss / tot_tok
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "lr": last_lr,
             "token_acc": tok_acc, "seq_acc": seq_acc}
        )
        print(
            f"epoch {epoch:2d}  loss {train_loss:.4f}  lr {last_lr:.2e}  "
            f"token_acc {tok_acc:.4f}  seq_acc {seq_acc:.4f}",
            flush=True,
        )

    elapsed = time.time() - t0
    final = history[-1]

    # qualitative sample
    sample_src, _, _ = next(data_gen(args.vocab, 3, 1, args.seq_len, device, seed=999))
    sample_mask = (sample_src != PAD).unsqueeze(1)
    sample_pred = greedy_decode(model, sample_src, sample_mask, args.seq_len, device)
    samples = [
        {"src": sample_src[i].tolist(), "pred": sample_pred[i].tolist(),
         "correct": sample_src[i].tolist() == sample_pred[i].tolist()}
        for i in range(sample_src.size(0))
    ]

    with open(os.path.join(args.artifacts, "history.jsonl"), "w") as f:
        for h in history:
            f.write(json.dumps(h) + "\n")
    with open(os.path.join(args.artifacts, "samples.json"), "w") as f:
        json.dump(samples, f, indent=2)

    # EVAL.md at repo root (the comparable result file)
    claim = "PASS" if final["seq_acc"] >= 0.95 else "PARTIAL" if final["seq_acc"] >= 0.5 else "FAIL"
    lines = [
        "# Minimal Transformer — Reproduction of *Attention Is All You Need* (1706.03762)",
        "",
        f"**Core-claim verdict: {claim}** — an architecture relying *entirely on "
        "attention* (no recurrence, no convolution) learns sequence transduction "
        "end-to-end.",
        "",
        "## Task",
        f"Synthetic sequence-copy task: target == source, vocab={args.vocab}, "
        f"seq_len={args.seq_len}. Greedy autoregressive decoding at eval.",
        "",
        "## Model (paper architecture)",
        f"- d_model={args.d_model}, heads={args.n_heads}, d_ff={args.d_ff}, "
        f"layers={args.n_layers} (enc & dec), dropout={args.dropout}",
        f"- parameters={n_params:,}",
        "- scaled dot-product + multi-head attention, sinusoidal positional "
        "encoding, label smoothing 0.1, Noam warmup LR (Adam β=(0.9,0.98)).",
        "",
        "## Final metrics",
        "| metric | value |",
        "|---|---|",
        f"| token accuracy | {final['token_acc']:.4f} |",
        f"| sequence accuracy | {final['seq_acc']:.4f} |",
        f"| final train loss | {final['train_loss']:.4f} |",
        f"| epochs | {args.epochs} |",
        f"| wall-clock (s) | {elapsed:.1f} |",
        f"| device | {device} |",
        "",
        "## Learning curve (token accuracy by epoch)",
        "| epoch | train_loss | token_acc | seq_acc |",
        "|---|---|---|---|",
    ]
    for h in history:
        lines.append(
            f"| {h['epoch']} | {h['train_loss']:.4f} | {h['token_acc']:.4f} | {h['seq_acc']:.4f} |"
        )
    lines += [
        "",
        "## Qualitative samples (src -> greedy decode)",
        "```",
    ]
    for s in samples:
        lines.append(f"src : {s['src']}")
        lines.append(f"pred: {s['pred']}   correct={s['correct']}")
    lines += ["```", ""]
    with open("EVAL.md", "w") as f:
        f.write("\n".join(lines))
    print("\nwrote EVAL.md", flush=True)
    print(f"FINAL token_acc={final['token_acc']:.4f} seq_acc={final['seq_acc']:.4f} verdict={claim}", flush=True)


if __name__ == "__main__":
    main()
