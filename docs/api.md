# Streaming API

## `POST /chat/stream`

Server-Sent Events. Authentication: `x-api-key` header.

### Request

```json
{
  "prompt": "string",
  "temperature": 0.7,
  "top_p": 0.95,
  "max_new_tokens": 512
}
```

### Events

- `event: token`: one per generated token
- `event: done`: end of stream

### `token` payload

```json
{
  "token": " however",
  "token_id": 4827,
  "logprob": -1.42,
  "regime":     {"id": 2, "name": "contested",    "p": 0.71},
  "community":  {"id": 47, "name": "academic-skeptic", "p_top1": 0.34, "topk": [[47, 0.34], [12, 0.21]]},
  "embedding_delta": 0.18,
  "contested": 0.62
}
```

Adapter keys are present only for adapters loaded at server startup.

## `POST /translate` (planned)

```json
{ "text": "string", "target_community": 47, "tau": 0.15 }
```

Response:

```json
{ "text": "string", "fidelity": 0.91, "accepted": true }
```
