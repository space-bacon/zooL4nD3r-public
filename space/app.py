"""zooL4nD3r demo Space (ZeroGPU, Gradio).

Single-shot cross-community translate over 961 discourse clusters.

Public artifact. No proprietary code from the zooL4nD3r runtime is imported.
Only depends on:
  - srt-adapter (public)
  - transformers, torch, gradio, spaces (public)
  - huggingface_hub (public)

Models / data pulled at runtime:
  - RiverRider/zooL4nD3r-v0.1     (adapter weights, Apache-2.0)
  - RiverRider/zoolander-corpus-v23  (val.jsonl + cluster_labels.json)
  - Qwen/Qwen2.5-7B-Instruct      (frozen backbone)
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import gradio as gr
import spaces
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ADAPTER_REPO = "RiverRider/zooL4nD3r-v0.1"
CORPUS_REPO = "RiverRider/zoolander-corpus-v23"
BACKBONE_ID = "Qwen/Qwen2.5-7B-Instruct"

CACHE_DIR = Path(os.getenv("ZOOLANDER_CACHE", "/data" if Path("/data").exists() else "/tmp/zoolander"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CENTROIDS_PATH = CACHE_DIR / "centroids.pt"
PROBES_PATH = CACHE_DIR / "probes.json"

PROBES_PER_CLUSTER = 32
MAX_SEQ_LEN = 256
ENCODE_BATCH = 16

# Lazily initialized in setup() under @spaces.GPU.
_state: dict[str, Any] = {}


def _load_cluster_labels() -> dict[int, str]:
    p = hf_hub_download(CORPUS_REPO, "cluster_labels.json", repo_type="dataset")
    raw = json.loads(Path(p).read_text())
    return {int(k): v for k, v in raw.items()}


def _select_probes(labels: dict[int, str]) -> dict[int, list[str]]:
    """Pick PROBES_PER_CLUSTER text snippets per fine cluster from val.jsonl."""
    if PROBES_PATH.exists():
        return {int(k): v for k, v in json.loads(PROBES_PATH.read_text()).items()}

    val_path = hf_hub_download(CORPUS_REPO, "val.jsonl", repo_type="dataset")
    by_cluster: dict[int, list[tuple[int, str]]] = defaultdict(list)
    with open(val_path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = row.get("cluster_id_fine")
            text = (row.get("text") or "").strip()
            if cid is None or not text:
                continue
            by_cluster[int(cid)].append((len(text), text))

    probes: dict[int, list[str]] = {}
    for cid in labels:
        rows = by_cluster.get(cid, [])
        # Highest-length rows = most context. Cheap centrality proxy without
        # needing density estimates.
        rows.sort(reverse=True)
        probes[cid] = [t for _, t in rows[:PROBES_PER_CLUSTER]]

    PROBES_PATH.write_text(json.dumps({str(k): v for k, v in probes.items()}))
    return probes


def _load_adapter(device: torch.device) -> Any:
    from srt.adapter import SRTAdapter
    from srt.config import SRTConfig

    weights_path = hf_hub_download(ADAPTER_REPO, "best_adapter.pt")
    cfg = SRTConfig()
    model = SRTAdapter(cfg).to(device)
    model.load_adapter(weights_path)
    model.eval()
    return model


def _load_backbone(device: torch.device):
    tok = AutoTokenizer.from_pretrained(BACKBONE_ID)
    model = AutoModelForCausalLM.from_pretrained(
        BACKBONE_ID,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()
    return tok, model


@torch.inference_mode()
def _encode(adapter, tokenizer, texts: list[str], device: torch.device) -> torch.Tensor:
    """Run texts through the adapter and return L2-normalized [N, 64] embeddings."""
    out = []
    for i in range(0, len(texts), ENCODE_BATCH):
        chunk = texts[i : i + ENCODE_BATCH]
        toks = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
            return_tensors="pt",
        ).to(device)
        ao = adapter(input_ids=toks.input_ids, attention_mask=toks.attention_mask)
        v = ao.community_output.encoded.detach().float()
        v = torch.nn.functional.normalize(v, dim=-1)
        out.append(v.cpu())
    return torch.cat(out, dim=0)


def _build_centroids(adapter, tokenizer, probes: dict[int, list[str]], device: torch.device) -> tuple[torch.Tensor, list[int]]:
    """Compute per-cluster centroid by averaging encoded probes."""
    if CENTROIDS_PATH.exists():
        blob = torch.load(CENTROIDS_PATH, map_location="cpu")
        return blob["centroids"], blob["cluster_ids"]

    cluster_ids = sorted(probes.keys())
    flat_texts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for cid in cluster_ids:
        ts = probes[cid]
        if not ts:
            spans.append((cursor, cursor))
            continue
        flat_texts.extend(ts)
        spans.append((cursor, cursor + len(ts)))
        cursor += len(ts)

    embs = _encode(adapter, tokenizer, flat_texts, device)
    cents = torch.zeros(len(cluster_ids), embs.shape[1])
    for i, (a, b) in enumerate(spans):
        if b > a:
            v = embs[a:b].mean(dim=0)
            v = torch.nn.functional.normalize(v, dim=-1)
            cents[i] = v
    torch.save({"centroids": cents, "cluster_ids": cluster_ids}, CENTROIDS_PATH)
    return cents, cluster_ids


def _setup_locked(device: torch.device) -> None:
    if _state.get("ready"):
        return
    print("[zoo] loading cluster labels")
    labels = _load_cluster_labels()
    print(f"[zoo] {len(labels)} cluster labels")

    print("[zoo] loading adapter")
    adapter = _load_adapter(device)
    adapter_tok = AutoTokenizer.from_pretrained(BACKBONE_ID)

    print("[zoo] loading instruct backbone")
    instruct_tok, instruct_model = _load_backbone(device)

    print("[zoo] selecting probes")
    probes = _select_probes(labels)

    print("[zoo] computing centroids")
    centroids, cluster_ids = _build_centroids(adapter, adapter_tok, probes, device)

    _state.update(
        {
            "ready": True,
            "device": device,
            "adapter": adapter,
            "adapter_tok": adapter_tok,
            "instruct_tok": instruct_tok,
            "instruct_model": instruct_model,
            "labels": labels,
            "probes": probes,
            "centroids": centroids,
            "cluster_ids": cluster_ids,
            "cid_to_idx": {cid: i for i, cid in enumerate(cluster_ids)},
        }
    )
    print("[zoo] ready")


def _format_label(cid: int, name: str) -> str:
    return f"{cid:>4d}  -  {name}"


def _parse_dropdown(choice: str) -> int:
    head = choice.split("-", 1)[0].strip()
    return int(head)


def _community_topk(emb: torch.Tensor, k: int = 3) -> list[tuple[int, str, float]]:
    cents = _state["centroids"]
    sims = (emb @ cents.T).squeeze(0)
    top_vals, top_idx = sims.topk(k)
    out = []
    for v, i in zip(top_vals.tolist(), top_idx.tolist()):
        cid = _state["cluster_ids"][i]
        out.append((cid, _state["labels"][cid], float(v)))
    return out


def _build_prompt(label: str, anchors: list[str], passage: str) -> str:
    anchor_block = "\n".join(f"- {a[:280].strip()}" for a in anchors[:2] if a)
    return (
        "You are rewriting a passage in the discourse style of a specific community.\n\n"
        f"Community label: {label}\n"
        f"Examples of how this community typically writes:\n{anchor_block}\n\n"
        f"Original passage:\n{passage.strip()}\n\n"
        f"Rewrite the passage in the style and register of the {label} community, "
        "preserving the original meaning. Output only the rewritten passage."
    )


@torch.inference_mode()
def _generate(prompt: str, max_new_tokens: int = 384) -> str:
    tok = _state["instruct_tok"]
    model = _state["instruct_model"]
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(_state["device"])
    out = model.generate(
        **ids,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        pad_token_id=tok.eos_token_id,
    )
    new = out[0][ids.input_ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip()


@spaces.GPU(duration=180)
def translate(passage: str, target_choice: str) -> tuple[str, str]:
    if not passage or not passage.strip():
        return "", "Enter a passage to translate."
    if not target_choice:
        return "", "Pick a target community."

    device = torch.device("cuda")
    _setup_locked(device)

    target_cid = _parse_dropdown(target_choice)
    target_label = _state["labels"][target_cid]
    anchors = _state["probes"].get(target_cid, [])

    src_emb = _encode(_state["adapter"], _state["adapter_tok"], [passage], device)
    src_top = _community_topk(src_emb, k=3)

    prompt = _build_prompt(target_label, anchors, passage)
    rewrite = _generate(prompt)

    rew_emb = _encode(_state["adapter"], _state["adapter_tok"], [rewrite], device)
    fidelity = float((src_emb @ rew_emb.T).item())
    target_idx = _state["cid_to_idx"][target_cid]
    target_centroid = _state["centroids"][target_idx : target_idx + 1]
    target_dist = float((rew_emb @ target_centroid.T).item())
    rew_top = _community_topk(rew_emb, k=3)

    info_lines = [
        f"Target community: `{target_cid}` - {target_label}",
        "",
        "Source top-3 communities:",
    ]
    for cid, name, s in src_top:
        info_lines.append(f"  - `{cid:>4d}` - {name}  (cos {s:+.3f})")
    info_lines += [
        "",
        "Rewrite top-3 communities:",
    ]
    for cid, name, s in rew_top:
        info_lines.append(f"  - `{cid:>4d}` - {name}  (cos {s:+.3f})")
    info_lines += [
        "",
        f"Fidelity (source vs rewrite, higher = more meaning preserved): **{fidelity:+.3f}**",
        f"Target hit (rewrite vs target centroid, higher = closer to target style): **{target_dist:+.3f}**",
    ]
    return rewrite, "\n".join(info_lines)


def _build_dropdown_choices() -> list[str]:
    """Built lazily on first GPU call. For UI we need a static list at app boot."""
    # Boot-time copy: download cluster_labels.json (CPU, fast) once.
    labels = _load_cluster_labels()
    return [_format_label(cid, name) for cid, name in sorted(labels.items())]


def build_app() -> gr.Blocks:
    choices = _build_dropdown_choices()

    with gr.Blocks(title="zooL4nD3r demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# zooL4nD3r demo\n"
            "Translate a passage across **961 learned discourse communities**, "
            "powered by [`RiverRider/zooL4nD3r-v0.1`](https://huggingface.co/RiverRider/zooL4nD3r-v0.1) "
            "(14.6 M-param adapter on frozen Qwen/Qwen2.5-7B).\n\n"
            "_First request bootstraps community centroids; expect a 3-4 minute warmup. "
            "Subsequent requests reuse the cache._"
        )
        with gr.Row():
            with gr.Column():
                passage = gr.Textbox(
                    label="Source passage",
                    lines=8,
                    placeholder="Paste a paragraph or two of text...",
                )
                target = gr.Dropdown(
                    label="Translate to community",
                    choices=choices,
                    value=choices[0] if choices else None,
                    filterable=True,
                )
                go = gr.Button("Translate", variant="primary")
            with gr.Column():
                rewrite = gr.Textbox(label="Rewritten passage", lines=8)
                info = gr.Markdown()

        go.click(translate, inputs=[passage, target], outputs=[rewrite, info])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.queue(max_size=8).launch()
