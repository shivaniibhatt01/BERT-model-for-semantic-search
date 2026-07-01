import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, Dataset
import math
import json
from datasets import load_dataset
import itertools
from transformers import get_linear_schedule_with_warmup
import json
from sklearn.metrics import f1_score
from scipy.stats import spearmanr
from transformers import RobertaTokenizerFast
from itertools import islice, chain
from torch.utils.data import DataLoader, Dataset                   
from datasets import load_dataset, Dataset as HFDataset 





# ==========================================
# 1. GEGLU Feed-Forward Network
# ==========================================
class GEGLUFFN(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.1):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.out_proj = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        projected = self.gate_proj(x)
        content, gate = projected.chunk(2, dim=-1)
        x = content * F.gelu(gate)
        x = self.dropout(x)
        return self.out_proj(x)


# ==========================================
# 2. Rotary Positional Embeddings (RoPE)
# ==========================================
def precompute_freqs_cis(dim, seq_len, theta=10000.0, device='cpu'):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[:dim // 2].float() / dim))
    t = torch.arange(seq_len, device=device)
    freqs = torch.outer(t, freqs.to(device)).float()
    return torch.cos(freqs), torch.sin(freqs)

def apply_rotary_emb(x, freqs_cos, freqs_sin):
    x1, x2 = x.chunk(2, dim=-1)
    x_rotated = torch.cat([-x2, x1], dim=-1)
    freqs_cos = torch.cat([freqs_cos, freqs_cos], dim=-1).unsqueeze(0).unsqueeze(0)
    freqs_sin = torch.cat([freqs_sin, freqs_sin], dim=-1).unsqueeze(0).unsqueeze(0)
    return (x * freqs_cos) + (x_rotated * freqs_sin)


# ==========================================
# 3. Modern Attention
# ==========================================
class ModernAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout



    def forward(self, x, mask=None, freqs_cos=None, freqs_sin=None):
        batch, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if freqs_cos is not None:
            q = apply_rotary_emb(q, freqs_cos, freqs_sin)
            k = apply_rotary_emb(k, freqs_cos, freqs_sin)

        float_mask = None
        if mask is not None:
            float_mask = torch.zeros_like(mask, dtype=x.dtype)
            float_mask = float_mask.masked_fill(~mask, -10000.0)
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=float_mask,
            dropout_p= self.dropout if self.training else 0.0
        )
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous().reshape(batch, seq_len, -1)
        return self.out_proj(attn_output)


# ==========================================
# 4. Transformer Block
# ==========================================
class ModernTransformerLayer(nn.Module):
    def __init__(self, d_model, n_heads, hidden_dim, dropout=0.1):
        super().__init__()
        self.attn = ModernAttention(d_model, n_heads)
        self.ffn = GEGLUFFN(d_model, hidden_dim)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, freqs_cos=None, freqs_sin=None):
        x = x + self.dropout(
            self.attn(
                self.norm1(x),
                mask=mask,
                freqs_cos=freqs_cos,
                freqs_sin=freqs_sin
            )
        )

        x = x + self.dropout(
            self.ffn(self.norm2(x))
        )
        return x


# ==========================================
# 5. ModernBERT Model
# ==========================================
class ModernBERT(nn.Module):
    # def __init__(self, vocab_size=30522, d_model=768, n_heads=12, num_layers=6, window_size=64):
    #     super().__init__()
    #     self.d_model = d_model
    #     self.n_heads = n_heads
    #     self.window_size = window_size
    #     self.vocab_size = vocab_size

    #     hidden_dim = int(d_model * (8 / 3))
    #     self.token_emb = nn.Embedding(vocab_size, d_model)
    #     self.layers = nn.ModuleList([
    #         ModernTransformerLayer(d_model, n_heads, hidden_dim)
    #         for _ in range(num_layers)
    #     ])
    #     self.final_norm = nn.LayerNorm(d_model)
    #     self.lm_head = nn.Linear(d_model, vocab_size)

    #     # ✅ FIX: Precompute RoPE and mask once, not on every forward pass
    #     self._freqs_cos = None
    #     self._freqs_sin = None
    #     self._local_mask = None

    def __init__(self, vocab_size=30522, d_model=384, n_heads=6, num_layers=6, window_size=64, num_classes=2):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads  # ✅ store explicitly
        self.window_size = window_size
        self.vocab_size = vocab_size

        hidden_dim = int(d_model * (8 / 3))
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            ModernTransformerLayer(d_model, n_heads, hidden_dim)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=True)
        self.lm_head.weight = self.token_emb.weight

        self._freqs_cos = None
        self._freqs_sin = None
        self._local_mask = None
        # self.mlm_dense = nn.Linear(d_model, d_model)
        # self.mlm_norm = nn.LayerNorm(d_model)
        self.embed_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model)
        )
        self.apply(self._init_weights)
        self.dropout = nn.Dropout(0.1)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def get_freqs(self, seq_len, device):
        if (self._freqs_cos is None or self._freqs_cos.shape[0] != seq_len or self._freqs_cos.device != device):
            self._freqs_cos, self._freqs_sin = precompute_freqs_cis(
            self.head_dim, seq_len, device=device
        )
        return self._freqs_cos, self._freqs_sin

    def get_local_mask(self, seq_len, device):
        if self._local_mask is None or self._local_mask.shape[-1] != seq_len:
            indices = torch.arange(seq_len, device=device)
            distance = torch.abs(indices.unsqueeze(0) - indices.unsqueeze(1))
            mask = distance <= self.window_size
            self._local_mask = mask.unsqueeze(0).unsqueeze(0)
        return self._local_mask.to(device)

    def forward(self, input_ids, attention_mask):
        device = input_ids.device
        seq_len = input_ids.shape[1]
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        x = self.token_emb(input_ids)
        freqs_cos, freqs_sin = self.get_freqs(seq_len, device)
        local_mask = self.get_local_mask(seq_len, device)

        for i, layer in enumerate(self.layers):

            combined_mask = attention_mask

            if i % 3 != 0:
                combined_mask = combined_mask & local_mask

            x = layer(x, mask=combined_mask, freqs_cos=freqs_cos, freqs_sin=freqs_sin)

        x = self.final_norm(x)
        # x = self.mlm_dense(x)
        # x = F.gelu(x)
        # x = self.mlm_norm(x)

        mask = attention_mask.squeeze(1).squeeze(1)

        masked_x = x * mask.unsqueeze(-1)

        pooled = masked_x.sum(dim=1) / mask.sum(dim=1, keepdim=True)
        pooled = self.embed_proj(pooled)
        pooled = F.normalize(pooled, p=2, dim=1)


        return pooled


  
class PairDatasetValidation(Dataset):
    def __init__(self, dataset):
        self.query = dataset["query"]
        self.passages = dataset["passage"]

    def __len__(self):
        return len(self.query)

    def __getitem__(self, idx):
        return self.query[idx], self.passages[idx]



# ==========================================


tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")

def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=False)  # Let group_texts handle length

def group_texts(examples, seq_len=128):
    concatenated = {k: list(chain(*examples[k])) for k in examples}
    total = (len(concatenated["input_ids"]) // seq_len) * seq_len  # Drop remainder
    return {
        k: [v[i : i + seq_len] for i in range(0, total, seq_len)]
        for k, v in concatenated.items()
    }

# ==========================================
# Main Training Script
# ==========================================


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ✅ FIX: Reduced batch size from 100 → 8 to prevent OOM
    BATCH_SIZE = 4
    SEQ_LEN = 128

    best_val_loss = float('inf')
    patience = 1
    patience_counter = 0
    training_history = []
    accumulation_steps = 4
    vocab_size = tokenizer.vocab_size
    epochs = 10
    model = ModernBERT(vocab_size=vocab_size, d_model=768, n_heads=12, num_layers=12, window_size=64)
    model.load_state_dict(torch.load(r"C:\Users\Shivani Bhatt\OneDrive\Desktop\mejor_project\best_modern_bert.pth", map_location=device), strict=False)
    model = model.to(device)
    model.eval()

    query = "who is cricketer Virat kohli"

    pessage =  [
    "Virat Kohli is an Indian cricketer known for his aggressive batting style and exceptional consistency across all formats of cricket. He has captained the Indian national team and is regarded as one of the best batsmen in modern cricket.",

    "Sachin Tendulkar, often called the 'God of Cricket', is a legendary Indian batsman who holds numerous records including the most international runs and centuries in cricket history.",

    "MS Dhoni is a former Indian cricket captain famous for his calm leadership, finishing abilities, and guiding India to victories in the 2007 T20 World Cup and 2011 Cricket World Cup.",

    "AB de Villiers, a former South African cricketer, was known for his innovative batting and ability to play shots all around the ground, earning him the nickname 'Mr. 360'.",

    "Brian Lara, the legendary West Indies batsman, is remembered for his elegant stroke play and for holding the record for the highest individual score in Test cricket.",

    "I Love Eating Banana"
]
    q_inputs = tokenizer(
                query,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )

    p_inputs = tokenizer(
                list(pessage),
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )

q_emb = model(q_inputs["input_ids"], q_inputs["attention_mask"].bool())
p_emb = model(p_inputs["input_ids"], p_inputs["attention_mask"].bool())
scores = torch.matmul(q_emb, p_emb.T)
print(scores)



# [[ 0.7751,  0.3569,  0.3215,  0.5324,  0.2028, -0.0019]]