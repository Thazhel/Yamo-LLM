import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self.token_embedding_table(idx) # (B, T, C)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss 
    
    @torch.no_grad() #Pendant la génération, on n'entraîne pas le modèle ; sans @torch.no_grad(), PyTorch continue de construire le graphe de calcul pour les gradients, ce qui consomme de la mémoire inutilement.
    def generate(self, idx: torch.Tensor, max_new_tokens: int):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :] # (B, C)
            probs = F.softmax(logits, dim=-1) # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, block_size: int):
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        super().__init__()
        self.n_head = n_head #nombre de têtes d'attention en parallèle : On découpe les X dimensions en Y têtes de X/Y dimensions chacune
        self.d_model = d_model #model dimension : taille du vecteur qui représente chaque token à l'intérieur du Transformer
        self.c_attn = nn.Linear(d_model, 3 * d_model) #transforme chaque token en 3 vecteurs (Query, Key, Value) en une fois
        self.c_proj = nn.Linear(d_model, d_model) #projection : couche de sortie qui re mélange le résultat des n_head
        self.register_buffer("bias", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape 
        q, k, v = self.c_attn(x).split(self.d_model, dim=2)
        d_k = C // self.n_head
        q = q.view(B, T, self.n_head, d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, d_k).transpose(1, 2)
        att = (q @ k.transpose(-2,-1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1,2).contiguous().view(B,T,C)
        return self.c_proj(y)

class MLP(nn.Module):
    def __init__(self, d_model:int):
        super().__init__()
        self.c_fc = nn.Linear(d_model, 4* d_model)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * d_model, d_model)
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):

    def __init__(self, d_model:int, n_head: int, block_size:int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head,block_size)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size:int, block_size:int, n_layer:int, n_head: int, d_model:int):
        super().__init__()
        self.block_size = block_size
        #---embedding--- 
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(block_size, d_model)
        #---N blocks---
        self.h = nn.ModuleList([Block(d_model, n_head, block_size) for _ in range(n_layer)])
        #---sortie---
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        #---partage des poids entre entrée & sortie ---
        self.wte.weight = self.lm_head.weight
        #--- init ---
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module):
        if isinstance(module,nn.Linear): 
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding): 
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.h: 
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None: loss = None
        else :loss = F.cross_entropy(logits.view(-1,logits.size(-1)), targets.view(-1))
        return (logits, loss)
    @torch.no_grad()
    def generate(self, idx : torch.Tensor, max_new_tokens: int):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] # (B, C)
            probs = F.softmax(logits, dim=-1) # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx