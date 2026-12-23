import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math

# Tokenizer
text = "床前明月光 疑是地上霜 举头望明月 低头思故乡"
chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: ''.join([itos[i] for i in ids])
data = torch.tensor(encode(text), dtype = torch.long)
V, T, D = len(chars), 16, 32

# Get batches
def get_batch(data, block_size):
    ix = torch.randint(len(data) - block_size, (1,)).item()
    x = data[ix: ix + block_size]
    y = data[ix + 1: ix + block_size + 1]
    return x, y

# Attention head
class attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = nn.Linear(D, D, bias = False)
        self.q = nn.Linear(D, D, bias = False)
        self.v = nn.Linear(D, D, bias = False)
        self.register_buffer('mask', torch.tril(torch.ones(T, T, dtype = torch.bool)))

    def forward(self, x):
        t, d = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        weights = q @ k.T / math.sqrt(d)
        weights = weights.masked_fill(self.mask[:t, :t] == 0, float('-inf'))
        weights = F.softmax(weights, dim = -1)
        out = weights @ v
        return out

# Tiny_GPT
class tiny_GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(V, D)
        self.pos_emb = nn.Embedding(T, D)
        self.norm_1 = nn.LayerNorm(D)
        self.attn = attention()
        self.norm_2 = nn.LayerNorm(D)
        self.ffn = nn.Sequential(nn.Linear(D, 4*D), nn.GELU(), nn.Linear(4*D, D))
        self.norm_3 = nn.LayerNorm(D)
        self.head = nn.Linear(D, V)
    def forward(self, idx):
        t = idx.size(0)
        x = self.token_emb(idx) + self.pos_emb(torch.arange(t))
        x = x + self.attn(self.norm_1(x))
        x = x + self.ffn(self.norm_2(x))
        logits = self.head(self.norm_3(x))
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens = 32):
        for _ in range(max_new_tokens):
            logits = self(idx[-T:])[-1,:]
            probs = logits.softmax(-1)
            next_id = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_id), dim=0)
        return idx

# Training and generating
if __name__ == '__main__':
    model = tiny_GPT()
    optimizer = optim.AdamW(model.parameters(), lr = 0.003)
    model.train()
    for step in range(1000):
        x, y = get_batch(data, T)
        logits = model(x)
        losses = F.cross_entropy(logits, y)
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

    prompt = torch.tensor(encode('床前明月光'), dtype=torch.long)
    result = model.generate(prompt)
    print(decode(result.tolist()))
