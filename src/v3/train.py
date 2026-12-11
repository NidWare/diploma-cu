"""Experiment 3 (v3): LoRA fine-tuning on the same Russian text with or without noise at the selected words.

Usage: train.py <base tag> --cond clean|noise --seed 0 [--steps N] [--bs 8] [--lr 1e-4] [--data-tag qwen]
Saves the adapter to results/v3/adapters/<base>_<cond>_s<seed>/ and the loss curves to the same folder (log.json).
The two conditions use the same paragraphs in the same order and the same target positions; only the input differs.
"""
import sys, json, time, math, argparse
import numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v3.common import ROOT, MODELS, DATA, OUT, DEV
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--cond", required=True, choices=["clean", "noise"])
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--r", type=int, default=16); ap.add_argument("--data-tag", default="qwen")
ap.add_argument("--data-seed", type=int, default=0); ap.add_argument("--name", default=None); ap.add_argument("--eval-every", type=int, default=250)
args = ap.parse_args()
name = args.name or f"{args.tag}_{args.cond}_s{args.seed}"
out_dir = OUT / "adapters" / name; out_dir.mkdir(parents=True, exist_ok=True)
D = torch.load(DATA / f"train_{args.data_tag}_s{args.data_seed}.pt", weights_only=False)
tr, va = D["train"], D["val"]
torch.manual_seed(args.seed); np.random.seed(args.seed)
import os, contextlib
if DEV == "cuda":   # shared machine: never take more than this share of the memory
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", "0.17")))
AMP = DEV == "cuda" and os.environ.get("AMP", "1") == "1"
def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16) if AMP else contextlib.nullcontext()
model = AutoModelForCausalLM.from_pretrained(ROOT / MODELS[args.tag], local_files_only=True, dtype=torch.float32).to(DEV)
cfg = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
order = np.random.default_rng(1000 + args.seed).permutation(len(tr["clean"]))
steps = args.steps or len(order) // args.bs
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
warm = 100
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
pad = 0


def batch(split, version, idx):
    ids = [split[version][i] for i in idx]; ms = [split["mask_" + version][i] for i in idx]
    T = max(len(x) for x in ids)
    inp = torch.full((len(idx), T), pad, dtype=torch.long); att = torch.zeros((len(idx), T), dtype=torch.long); lab = torch.full((len(idx), T), -100, dtype=torch.long)
    for j, (x, m) in enumerate(zip(ids, ms)):
        x = torch.from_numpy(x.astype(np.int64)); m = torch.from_numpy(m.astype(np.int64))
        inp[j, :len(x)] = x; att[j, :len(x)] = 1; lab[j, :len(x)] = torch.where(m == 1, x, torch.full_like(x, -100))
    return inp.to(DEV), att.to(DEV), lab.to(DEV)


@torch.no_grad()
def val_loss(version, n=96):
    model.eval(); tot = cnt = 0
    for s in range(0, n, 16):
        inp, att, lab = batch(va, version, list(range(s, min(s + 16, n))))
        with amp():
            l_ = model(input_ids=inp, attention_mask=att, labels=lab).loss
        k = int((lab[:, 1:] != -100).sum()); tot += float(l_) * k; cnt += k
    model.train(); return tot / cnt


print(f"{name}: {steps} steps x {args.bs}, {n_train / 1e6:.1f}M trainable parameters, data {args.data_tag}/s{args.data_seed}, device {DEV}, mixed precision {AMP}", flush=True)
log = dict(args=vars(args), train=[], val=[]); t0 = time.time(); run = []
log["val"].append(dict(step=0, clean=val_loss("clean"), noise=val_loss("noise")))
print("  step 0 val", log["val"][-1], flush=True)
model.train()
for step in range(steps):
    idx = order[step * args.bs:(step + 1) * args.bs]
    inp, att, lab = batch(tr, args.cond, idx)
    with amp():
        loss = model(input_ids=inp, attention_mask=att, labels=lab).loss
    loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True); run.append(loss.item())
    if step == 5:   # peak memory of the training process after a few steps
        if DEV == "mps":
            print(f"  memory: MPS allocated {torch.mps.current_allocated_memory() / 1e9:.1f} GB, driver {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)
        elif DEV == "cuda":
            print(f"  memory: CUDA peak allocated {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, reserved {torch.cuda.memory_reserved() / 1e9:.1f} GB", flush=True)
    if not math.isfinite(run[-1]):
        raise SystemExit(f"loss is not finite at step {step}")
    if (step + 1) % 50 == 0:
        log["train"].append(dict(step=step + 1, loss=float(np.mean(run[-50:]))))
    if (step + 1) % args.eval_every == 0 or step + 1 == steps:
        log["val"].append(dict(step=step + 1, clean=val_loss("clean"), noise=val_loss("noise")))
        el = time.time() - t0
        print(f"  step {step + 1}/{steps} train {np.mean(run[-50:]):.3f} val clean {log['val'][-1]['clean']:.3f} noise {log['val'][-1]['noise']:.3f} "
              f"{el / (step + 1):.2f} s/step eta {el / (step + 1) * (steps - step - 1) / 60:.0f} min", flush=True)
        (out_dir / "log.json").write_text(json.dumps(log))
model.save_pretrained(out_dir)
(out_dir / "log.json").write_text(json.dumps(log))
print(f"saved {out_dir} in {(time.time() - t0) / 60:.1f} min")
