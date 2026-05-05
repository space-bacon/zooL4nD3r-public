# zooL4nD3r v0.1 — model card

`zooL4nD3r-v0.1` is a 14.6M-parameter side-channel adapter for
`Qwen/Qwen2.5-7B`. It reads hidden states from the frozen backbone and emits
a 64-dimensional L2-normalized embedding that places each input on a learned
community-discourse manifold (961 fine clusters, ~200 coarse).

It is **not** a sentence-similarity model. It is a community / discourse-mode
classifier intended to run as a read-only side-channel during chat decoding.

## Model details

| | |
|---|---|
| Backbone (frozen) | `Qwen/Qwen2.5-7B` |
| Adapter params | 14,562,627 |
| Hidden dim | 3584 |
| Backbone layers | 28 |
| MAH heads at layers | 7, 14, 21 |
| Inject heads at layers | 14, 21 |
| Community head at layer | 4 |
| Output | 64-d L2-normalized vector (`community_output.encoded`) |
| License | Apache-2.0 |
| Training data | `RiverRider/zoolander-corpus-v23` (89k train, 4k val) |

## Intended use

- **Per-token community routing inside the zooL4nD3r runtime** (the primary
  use case). The adapter rides a frozen Qwen2.5-7B forward pass, exposing a
  community-membership score per generated token.
- **Document clustering / topic discovery** over chat, dialog, philosophy,
  semiotics, and long-form QA corpora.
- **Steering substrate** for translate-across-communities flows in the
  zooL4nD3r runtime.

## Out of scope

- Sentence-pair similarity (use `RiverRider/srt-adapter-v22c_a050` or
  `mixedbread-ai/mxbai-embed-large-v1`).
- Short-text intent classification (Banking77-style).
- Standalone retrieval over arbitrary domains (the manifold reflects
  `corpus_v23`'s domain mix; out-of-domain inputs may collapse).

## How to use

```python
import torch
from srt.adapter import SRTAdapter
from srt.config import SRTConfig
from huggingface_hub import hf_hub_download

ckpt = hf_hub_download("RiverRider/zoolander-v0.1", "best_adapter.pt")
model = SRTAdapter(SRTConfig()).cuda().eval()
model.load_adapter(ckpt)

# In a typical use, wrap your text in Qwen2.5 tokenizer and run model(...)
# to get community_output.encoded — a 64-d vector that lives on the
# community manifold.
```

For the production runtime (per-token side-channel over a streaming chat
session), see the zooL4nD3r project page; the adapter alone is the open
artifact.

## Evaluation

Full report: see `docs/training_v0.1.md` in the source repo.

Headline numbers vs the prior SRT-adapter SOTA `srt-adapter-v22c_a050`:

| benchmark | zooL4nD3r-v0.1 | srt-adapter-v22c_a050 |
|---|---:|---:|
| corpus_v23 fine recall@1 (in-domain) | **0.613** | 0.402 |
| corpus_v23 fine NMI | **0.857** | 0.783 |
| corpus_v23 coarse ARI | **0.413** | 0.163 |
| MTEB RedditClusteringP2P.v2 | **0.500** | 0.488 |
| MTEB-STS mean (out of scope) | 0.219 | 0.364 |

The v22c_a050 baseline is the best general-STS adapter in the SRT family. v0.1
trades general STS for decisive in-domain community discrimination, which is
the objective it was trained on.

## Training summary

- Loss: SupCon-style InfoNCE on community-cluster sibling pairs, k=4 negatives
  sampled cross-coarse, batch 16/seq 128.
- Optim: AdamW lr 3e-4 cosine, 200 warmup, 10 epochs (27,900 steps).
- Hardware: 2× RTX PRO 6000 Blackwell DDP, ~6h22m wall.
- Best ckpt: step 8500 (~epoch 3, val recall@1 = 0.0212). Subsequent epochs
  overfit; save-best-only kept the right artifact.

## Limitations

- Trained on English-only text. Cross-lingual community geometry transfers
  partially (gains on en-bn, en-ml, en-ta STS17) but is not a multilingual
  embedding.
- Discourse manifold is shaped by the `corpus_v23` domain mix (43% dialog,
  33% QA, 24% scholarly). Inputs from very different domains (code, legal,
  medical) project onto this manifold somewhat arbitrarily.
- Community labels (961 fine, ~200 coarse) are derived by Anthropic
  `claude-sonnet-4-5` over HDBSCAN clusters. Labels reflect that model's
  taxonomic priors.

## Citation

```bibtex
@misc{zoolander-v0.1,
  title  = {zooL4nD3r v0.1: A community-discourse side-channel adapter for Qwen2.5-7B},
  author = {RiverRider},
  year   = {2026},
  url    = {https://huggingface.co/RiverRider/zoolander-v0.1}
}
```

## Built on

- [SRT-Adapter](https://github.com/space-bacon/SRT) — adapter architecture and
  training code.
- Prior SOTA in the same architecture family: `RiverRider/srt-adapter-v22c_a050`.
