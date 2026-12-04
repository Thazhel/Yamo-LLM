import math, tomllib
from pathlib import Path
import numpy as np
import torch
from model import GPT
from tokenizer import BPETokenizer


with open("configs/step4_gpt_test.toml", "rb") as f:
    step4_GPT = tomllib.load(f)

torch.manual_seed(step4_GPT["training"]["seed"])

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = BPETokenizer.load(step4_GPT["data"]["tokenizer_path"])


warmup_steps = step4_GPT["training"]["warmup_steps"]
max_steps = step4_GPT["training"]["max_steps"]
learning_rate = step4_GPT["training"]["learning_rate"]
min_lr = step4_GPT["training"]["min_lr"]

def get_batch(split: str):
    block_size = step4_GPT["model"]["block_size"]
    batch_size = step4_GPT["training"]["batch_size"]
    data_path = step4_GPT["data"][f"{split}_bin"] if split == "train" or split == "val" else None
    if data_path is None:
        raise ValueError(f"Split invalide : {split} doit etre val ou train")
    data = np.memmap(data_path,dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i: i + block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64)) for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

def get_lr(step:int) -> float:

    if step < warmup_steps:
        return learning_rate * (step +1)/warmup_steps
    if step >= max_steps:
        return min_lr
    else :
        decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (learning_rate - min_lr)

def configure_optimizer(model, weight_decay, learning_rate):
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    decay_params = []
    nodecay_params = []
    for param in param_dict.values():
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )

model_args = step4_GPT["model"]
model = GPT(**model_args).to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(step4_GPT["training"]["eval_iters"])
        for k in range(step4_GPT["training"]["eval_iters"]):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

optimizer = configure_optimizer(model,step4_GPT["training"]["weight_decay"], learning_rate)

out_dir = Path(step4_GPT["training"]["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)

start_step = 0
best_val_loss = float("inf")
if step4_GPT["training"]["resume"] and (out_dir/"last.pt").exists():
    ckpt = torch.load(out_dir/"last.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_step = ckpt["step"] + 1
    best_val_loss = ckpt["best_val_loss"]

for step in range(start_step, max_steps):
    lr = get_lr(step)
    for pg in optimizer.param_groups: 
        pg["lr"] = lr
    if step % step4_GPT["training"]["eval_interval"] == 0 or step == max_steps - 1:
        losses = estimate_loss()
        print(f"step : {step} | train loss : {losses["train"]} | val loss : {losses["val"]} | lr : {lr}")
        is_best = losses["val"] < best_val_loss
        if is_best:
            best_val_loss = losses["val"]

        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "best_val_loss": best_val_loss, "model_args": model_args}
        torch.save(checkpoint, out_dir/"last.pt")
        if is_best:
            torch.save(checkpoint, out_dir/"best.pt")

    xb, yb = get_batch("train")
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device=="cuda")): logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), step4_GPT["training"]["grad_clip"])
    optimizer.step()
        
context =torch.zeros((1,1),dtype=torch.long, device=device)
out = model.generate(context, 500)
print(tokenizer.decode(out[0].tolist()))