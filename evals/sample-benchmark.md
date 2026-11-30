# Sample benchmark run

Run date: 2026-11-30  
Answer model: `qwen2.5:3b`  
Embedding model: `embeddinggemma`  
Corpus: one fictional handbook, four heading-aware passages  
Benchmark: 12 hand-authored questions (10 answerable, 2 unsupported)  
Retrieval setting: top-k = 2

| Mode | Expected-section recall@2 | Answerability accuracy | Unsupported precision | Unsupported recall |
|---|---:|---:|---:|---:|
| BM25 keyword | 0.90 | 0.9167 | 0.6667 | 1.00 |
| Hybrid RRF | 1.00 | 1.00 | 1.00 | 1.00 |

These are results from one run on a tiny, hand-authored fixture using the local models listed above. They demonstrate how the evaluator compares retrieval modes; they are not a general quality claim. Model outputs can vary, and the benchmark is too small to support statistical conclusions. Re-run it with:

```bash
python evaluate.py --retrieval keyword --top-k 2
python evaluate.py --retrieval hybrid --top-k 2
```

Expand the benchmark with representative, permission-cleared examples before using the results to make deployment decisions or résumé performance claims.
