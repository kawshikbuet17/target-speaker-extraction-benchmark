# Results: ClearerVoice-Studio SpEx+ (WSJ0-2mix, 8 kHz)

- Status: done
- Device: cpu (Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz), precision fp32, CPU threads 1
- Test set: tsebench-v1 (1 items, manifest 0e02e295d6076576)
- Variants tested: HF alibabasglab/log_wsj0-2mix_speech_SpEx-plus_2spk last_best_checkpoint.pt (model code: ClearerVoice-Studio @ 6b3774d)
- Params: 11138734 (measured)  Disk: 134.26 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 1.274 |
| Mode | offline |
| Audio (s, timing subset) | 22.49 |
| Processing (s, median of 3) | 18.939 |
| RTF | 0.842 |
| RTFx | 1.19 |
| Algorithmic latency | whole file (non-causal model, gLN over the file) |
| Peak GPU mem (MB) | not measured |
| Peak RAM (MB) | 1166.9 |

## Notes

- 8 kHz model: input 16->8 kHz, output 8->16 kHz (no content above 4 kHz).
- Whole file in one pass (time-domain conv net, memory grows linearly with length).
- Output = decoded_1 (short-window decoder), as in the repo's test path. No input normalization (as in training).
- Trained only on clean WSJ0-2mix (101 speakers, 2-speaker mixtures, no noise).
