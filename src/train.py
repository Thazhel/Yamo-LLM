import tomllib
import torch
from model import BigramLanguageModel
from tokenizer import CharTokenizer

with open("configs/step0_bigram.toml", "rb") as f:
    step0_bigram = tomllib.load(f)

torch.manual_seed(step0_bigram["training"]["seed"])

device = "cuda" if torch.cuda.is_available() else "cpu"

with open("data/corpus.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = CharTokenizer(text)

data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

train_data = data[:int(0.9 * len(data))]
val_data = data[int(0.9 * len(data)):]

def get_batch(split:str):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - step0_bigram["training"]["block_size"], (step0_bigram["training"]["batch_size"],))
    x = torch.stack([data[i:i+step0_bigram["training"]["block_size"]] for i in ix])
    y = torch.stack([data[i+1:i+1+step0_bigram["training"]["block_size"]] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(step0_bigram["training"]["eval_iters"])
        for k in range(step0_bigram["training"]["eval_iters"]):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

#boucle

model = BigramLanguageModel(tokenizer.vocab_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=step0_bigram["training"]["learning_rate"])
for iter in range(0, step0_bigram["training"]["max_steps"]):
    if iter % step0_bigram["training"]["eval_interval"] == 0 or iter == step0_bigram["training"]["max_steps"] - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
ids =model.generate(context, max_new_tokens=500)[0].tolist()
print(tokenizer.decode(ids))
