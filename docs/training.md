# zooL4nD3r v0.1 — training & evaluation report

Date: 2026-05-05.
Adapter: [`RiverRider/zoolander-v0.1`](https://huggingface.co/RiverRider/zoolander-v0.1) (private).
Corpus: [`RiverRider/zoolander-corpus-v23`](https://huggingface.co/datasets/RiverRider/zoolander-corpus-v23) (private).
Backbone: `Qwen/Qwen2.5-7B` (frozen).
Trainable params: 14,562,627 (adapter only). Frozen: 7,615,616,512 (backbone).

## Mission

Learn a community-discrimination embedding over a curated multi-domain dialog
+ QA + scholarly corpus, so the zooL4nD3r runtime can attach it as a read-only
side-channel that emits per-token community labels during chat.

## Corpus (`corpus_v23`)

| Source | rows in raw pool | % |
|---|---:|---:|
| WildChat dialog | 114,510 | 25.3 |
| UltraChat | 50,000 | 11.0 |
| ELI5 | 50,000 | 11.0 |
| StackExchange | 50,000 | 11.0 |
| PhilArchive open-access | 45,049 | 10.0 |
| HH-RLHF dialog | 40,510 | 8.9 |
| OASST dialog | 40,481 | 8.9 |
| Computational-semiotics arXiv | 26,578 | 5.9 |
| Wikipedia (encyclopedic) | 16,954 | 3.7 |
| Wikipedia random | 4,992 | 1.1 |
| Encyclopedia of Philosophy | 4,620 | 1.0 |
| OpenAlex | 3,494 | 0.8 |
| Public-domain philosophy canon | 3,449 | 0.8 |
| Tartu semiotics | 1,038 | 0.2 |
| Other niche scholarly | < 1,000 each | < 0.5 |
| **Total scanned** | **452,666** | |
| Kept after dedup + license filter | 93,304 | |
| Train | 89,291 | |
| Val | 4,013 | |

Two-pass clustering produced **961 fine clusters** (HDBSCAN over backbone
encodings) and ~200 coarse clusters. Fine clusters labeled by Anthropic
`claude-sonnet-4-5` (e.g. `russian-ukrainian-ai-assistant`,
`chinese-programming-translation`, `crossover-fanfiction-reactions`,
`sports-conference-scripts`).

## Training recipe

| | |
|---|---|
| Loss | SupCon-style InfoNCE on community-cluster siblings |
| Pair mining | positive = different row sharing `cluster_id_fine`; negatives sampled cross-coarse |
| Negatives per row | 4 |
| Batch / seq | 16 / 128 |
| Optim | AdamW, lr 3e-4 cosine, 200 warmup steps |
| Epochs | 10 (27,900 steps) |
| DDP | 2× RTX PRO 6000 Blackwell, `static_graph=True`, cross-rank negatives via `all_gather_with_grad` |
| Wall clock | ~6h22m |
| Effective batch | 32 (batch × world_size) |

## Checkpoint selection

Save-best-only on val recall@1 (hard pair-mined val, n=3829).

| step | epoch | val recall@1 | val MRR | note |
|---:|---:|---:|---:|---|
| 8500 | ~3 | **0.0212** | 0.157 | **best, locked** |
| 14500 | 5 | 0.0196 | 0.167 | |
| 19000 | 7 | 0.0191 | 0.167 | |
| 24000 | 8.5 | 0.0178 | 0.167 | overfit |
| 27500 | 10 | 0.0180 | 0.167 | final |

Train acc rose 0.60 → 0.85+ while val recall@1 declined from 0.021 to 0.018:
classic overfitting after epoch 3. The save-best logic worked exactly as
intended; `best_adapter.pt` is the artifact to use.

## Evaluation suite

7 evals across 3 categories: STS (general sentence similarity, the wrong
objective for this model), in-distribution retrieval & clustering on
`corpus_v23` val (the right objective), and out-of-distribution clustering
(transfer test).

Baseline comparator: `RiverRider/srt-adapter-v22c_a050`, the current general-STS
SOTA in the SRT-adapter family (mean MTEB-STS 0.374 across 40 subsets).

### A. In-distribution retrieval on `corpus_v23` val (n=4013)

Encode each doc, retrieve top-50 by cosine excluding self, hit = retrieved
doc shares cluster id.

| metric | zooL4nD3r-v0.1 | srt-adapter-v22c_a050 | Δ |
|---|---:|---:|---:|
| **Fine** recall@1 | **0.6133** | 0.4017 | **+0.2116** |
| Fine recall@5 | **0.7894** | 0.6050 | **+0.1844** |
| Fine recall@10 | **0.8400** | 0.6903 | **+0.1498** |
| Fine recall@50 | **0.9215** | 0.8348 | **+0.0867** |
| Fine MRR@50 | **0.6937** | 0.4970 | **+0.1967** |
| **Coarse** recall@1 | **0.6913** | 0.4652 | **+0.2261** |
| Coarse recall@5 | **0.8734** | 0.7241 | **+0.1493** |
| Coarse MRR@50 | **0.7723** | 0.5805 | **+0.1918** |

### B. KMeans clustering on `corpus_v23` val

| metric | zooL4nD3r-v0.1 | srt-adapter-v22c_a050 | Δ |
|---|---:|---:|---:|
| Fine NMI (k=844) | **0.857** | 0.783 | **+0.074** |
| Fine ARI | **0.313** | 0.130 | **+0.183** |
| Fine v-measure | **0.857** | 0.783 | **+0.074** |
| Coarse NMI (k=200) | **0.773** | 0.629 | **+0.144** |
| Coarse ARI | **0.413** | 0.163 | **+0.250** |

### C. Out-of-distribution MTEB Clustering (transfer test)

| task | zooL4nD3r-v0.1 | srt-adapter-v22c_a050 | Δ |
|---|---:|---:|---:|
| RedditClusteringP2P.v2 | **0.500** | 0.488 | **+0.012** |
| StackExchangeClustering.v2 | 0.451 | 0.489 | -0.038 |
| RedditClustering.v2 | 0.248 | 0.350 | -0.102 |
| TwentyNewsgroupsClustering.v2 | 0.133 | 0.277 | -0.144 |
| Banking77Classification | 0.109 | 0.306 | -0.197 |

### D. MTEB-STS (out of scope, included for completeness)

Mean main_score over 39 STS subsets: zooL4nD3r-v0.1 **0.219** vs
srt-adapter-v22c_a050 **0.364**. Lost on 28/39 subsets. This is the expected
profile: the v0.1 training objective is community discrimination, not graded
sentence-pair similarity. v22c_a050 was trained with explicit STS supervision
via mxbai teacher distillation, so it is the wrong baseline for v0.1's
objective. Reported here as a regression check, not a primary metric.

Notable wins: cross-lingual subsets where surface form differs (en-bn +0.250,
en-ml +0.179, en-ta +0.155, en-te +0.128, en-tr +0.094) — community geometry
transfers across languages even though training was English-only.

## Headline result

zooL4nD3r v0.1 learned its trained objective decisively: fine recall@1 jumps
from 40% to 61%, coarse ARI nearly triples (0.16 → 0.41). The trade-off is
loss of general STS calibration and weakened transfer to short-text intent
classification (Banking77). Long-form clustering transfers fine (RedditP2P
+0.012). For its intended runtime role (per-token community side-channel on
chat-length inputs over a curated discourse-mode space), v0.1 is the strongest
adapter we have.

## Reproducing the eval

```bash
python scripts/eval_corpus_v23.py \
    --backbone Qwen/Qwen2.5-7B \
    --adapter <path-to-best_adapter.pt> \
    --val <path-to-corpus_v23/val.jsonl> \
    --output-dir eval_results/<tag>
```

Runs in ~30s on a single Blackwell. Output: `v23_eval_summary.json` with the
A / B / C blocks above.

## What's next

- v0.2: re-run with a larger seq length (256) to better match runtime
  conditions, and a CoSENT-style soft-label head over teacher cosines on the
  same pair pool, to recover some general STS without losing community
  discrimination.
- Domain-specific siblings (medical, legal, code) trained from the same
  pipeline on filtered subsets of `corpus_v23`.
- Soup `zooL4nD3r-v0.1 + srt-adapter-v22c_a050` at α ∈ {0.3, 0.5, 0.7} as a
  cheap Pareto experiment (souping has won twice in the SRT-adapter line).
