# Architecture

`zooL4nD3r` runs a frozen LLM with a *zoo* of SRT adapters attached as
read-only side-channels over the same forward pass.

```
user msg
  └─► BackboneRunner (Qwen2.5-7B-Instruct, frozen, hooked at layer L)
        ├─► next-token logits ──────────────► chat token stream
        └─► hidden states h_t ──► MultiAdapter
                                    ├─ regime
                                    ├─ community
                                    ├─ embedding
                                    ├─ contested
                                    └─ domain_*
                                          └─► sidecar JSON per token
```

Streaming protocol: SSE, one event per generated token, payload =
`{token, token_id, logprob, regime, community, embedding_delta, contested, ...}`.

## Translation slider

Two modes:

- **Generation steering**: slider sets the inject channel (FiLM modulation
  of hidden states pre-final-LN), biasing next-token decoding toward the
  selected community's idiom.
- **Cross-community translation**: slider re-paraphrases the current
  message across the community simplex, anchored by the embedding adapter
  as a fidelity gate (cosine similarity ≥ 1 − τ to source).

Implementation tiers: T1 single-shot paraphrase (v0.1), T2 cached anchors
with morph interpolation (v0.2), T3 continuous re-decode (research).

## IP boundary

Public (depended on, not contained): `srt-adapter` package, adapter weights
on Hugging Face. Proprietary (this repo): multi-adapter orchestration,
translation engine, streaming protocol, chat UI, deployment.
