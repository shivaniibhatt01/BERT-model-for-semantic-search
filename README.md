<<<<<<< HEAD
# BERT Model for Semantic Search

A ModernBERT-style transformer encoder built from scratch in PyTorch, pre-trained with a masked language modeling (MLM) objective and fine-tuned for semantic search / passage retrieval. Given a natural language query, the model ranks candidate passages by semantic similarity rather than keyword overlap.

## Highlights
- Custom transformer architecture inspired by ModernBERT:
  - Rotary positional embeddings (RoPE)
  - GEGLU feed-forward layers
  - Alternating local/global attention windows
  - Mean pooling + L2-normalized sentence embeddings
- Two-stage training:
  1. **Pre-training** with masked language modeling on raw text
  2. **Fine-tuning** on query-passage pairs for semantic similarity/retrieval
- Evaluated on **MS MARCO** and **Natural Questions (NQ)** retrieval benchmarks

## Project Structure
```
├── pdfs/                              # Sample PDF documents used for testing search
├── pre_traning_and_finetunning/
│   ├── pre_traning.ipynb              # MLM pre-training notebook
│   ├── finetunning.ipynb              # Fine-tuning notebook (stage 1)
│   ├── finetunning-step2.ipynb        # Fine-tuning notebook (stage 2)
│   ├── evaluating-model...ipynb       # Evaluation notebook
│   └── test.py                        # Model definition + demo inference script
├── test_result/
│   ├── metrics.txt                    # Pre-training metrics per batch/epoch
│   ├── msmarco_results.json           # Retrieval metrics on MS MARCO
│   ├── nq_results.json                # Retrieval metrics on NQ
│   └── nqFineTunning.json             # Fine-tuning loss curve on NQ
└── best_modern_bert.pth               # Trained model weights (tracked via Git LFS)
```

## Model Architecture
- Vocabulary: RoBERTa tokenizer (`roberta-base`)
- Hidden size: 768, Attention heads: 12, Layers: 12 (configurable)
- Local attention window: 64 tokens, applied on 2 out of every 3 layers
- Pooling: attention-mask-weighted mean pooling over token embeddings, followed by a projection layer and L2 normalization

## Results

### Pre-training (MLM)
Final metrics after 8 batches of training:
| Metric | Value |
|---|---|
| Loss | 0.9979 |
| Perplexity | 2.7126 |
| MLM Accuracy | 0.7502 |
| F1 Score | 0.7450 |

### Retrieval Evaluation

**MS MARCO** (500 queries)
| Metric | @1 | @5 | @10 | @100 |
|---|---|---|---|---|
| Recall | 0.468 | 0.658 | 0.706 | 0.840 |
| MRR | 0.468 | 0.537 | 0.543 | 0.550 |
| NDCG | 0.468 | 0.561 | 0.578 | 0.608 |

MAP: 0.543

**Natural Questions (NQ)** (300 queries)
| Metric | @1 | @5 | @10 | @100 |
|---|---|---|---|---|
| Recall | 0.337 | 0.490 | 0.550 | 0.760 |
| MRR | 0.337 | 0.398 | 0.407 | 0.414 |
| NDCG | 0.337 | 0.388 | 0.407 | 0.453 |

MAP: 0.372

## Installation
```bash
git clone https://github.com/shivaniibhatt01/BERT-model-for-semantic-search
cd BERT-model-for-semantic-search
git lfs pull   # downloads the model weights
pip install torch transformers datasets scikit-learn scipy
```

## Usage
```python
import torch
from transformers import RobertaTokenizerFast
from test import ModernBERT  # model class defined in test.py

tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")
model = ModernBERT(vocab_size=tokenizer.vocab_size, d_model=768, n_heads=12, num_layers=12, window_size=64)
model.load_state_dict(torch.load("best_modern_bert.pth", map_location="cpu"), strict=False)
model.eval()

query = "who is cricketer Virat Kohli"
passages = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting style...",
    "Sachin Tendulkar, often called the 'God of Cricket'...",
    "I Love Eating Banana"
]

q_inputs = tokenizer(query, padding=True, truncation=True, max_length=128, return_tensors="pt")
p_inputs = tokenizer(passages, padding=True, truncation=True, max_length=128, return_tensors="pt")

q_emb = model(q_inputs["input_ids"], q_inputs["attention_mask"].bool())
p_emb = model(p_inputs["input_ids"], p_inputs["attention_mask"].bool())

scores = torch.matmul(q_emb, p_emb.T)
print(scores)  # higher score = more semantically relevant passage
```

## Known Limitations / TODO
- [ ] Replace hardcoded local file paths in `test.py` with relative paths
- [ ] Add a `requirements.txt` for reproducible installs
- [ ] Separate model definition, training, and inference into distinct scripts
- [ ] Extend evaluation to PDF-based retrieval (the `pdfs/` folder is currently for manual testing)

## License
[Add your license here, e.g., MIT]
=======
# copy the downloaded README.md into your project folder, then:
git add README.md
git commit -m "Add README"
git push origin main
>>>>>>> d9583cc3cf5134400831f854ce46cab931628116
