# Results: AuK (Tencent Hunyuan)

- Status: blocked (needs ~17 GiB VRAM even with CPU offload (T4 has 15 GB); its TSE is text-prompted (by what the speaker says), not enrollment-based)
- Device: None (None), precision None, CPU threads None
- Test set: None (None items, manifest None)
- Variants tested: -
- Params: not measured (None)  Disk: not measured MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | not measured |
| Mode | not measured |
| Audio (s, timing subset) | not measured |
| Processing (s, median of 3) | not measured |
| RTF | not measured |
| RTFx | not measured |
| Algorithmic latency | not measured |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | not measured |

## Not measured

- all: not run: card reports 16.75-16.98 GiB peak VRAM with CPU offload (bf16, A800); the T4 has 15 GB and no bf16
