# Results: NeMo cascaded diarizer (TitaNet + MSDD) + enrollment pick (cos >= tau)

- Status: done
- Device: cuda (Tesla T4), precision fp32, CPU threads 20
- Test set: tsebench-v1 (34 items, manifest 0e02e295d6076576)
- Variants tested: NeMo 2.5.3 NeuralDiarizer: vad_multilingual_marblenet + diar_msdd_telephonic (TitaNet-L inside, multiscale 1.5-0.5 s, NME spectral clustering, MSDD sigmoid 0.7), API default config
- Params: 28838457 (measured)  Disk: 108.11 MB

## Speed and memory

| Metric | Value |
|---|---|
| Load time (s) | 4.228 |
| Mode | offline |
| Audio (s, timing subset) | 195.81 |
| Processing (s, median of 3) | 9.876 |
| RTF | 0.05 |
| RTFx | 19.83 |
| Algorithmic latency | whole file (offline clustering) |
| Peak GPU mem (MB) | 1912 |
| Peak RAM (MB) | 2541.3 |

## Quality

Whisper reference: faster-whisper large-v3-turbo, beam 5, temperature 0.0, on cuda (see parent README).

| Metric | Value |
|---|---|
| si_sdr_db | 4.042 |
| si_sdri_db | 0.115 |
| si_sdri_db_by_sir.0 | 0.136 |
| si_sdri_db_by_sir.5 | -0.149 |
| si_sdri_db_by_sir.10 | 0.357 |
| wer_synthetic_clean_target | 0.022 |
| wer_synthetic_raw | 0.313 |
| wer_synthetic_gated | 0.274 |
| wer_real_raw | 0.265 |
| wer_real_gated | 0.061 |
| wer_synthetic_raw_median_item | 0.05 |
| wer_synthetic_gated_median_item | 0.158 |
| wer_real_raw_median_item | 0.171 |
| wer_real_gated_median_item | 0.035 |
| leaked_words_per_min_raw | 42.018 |
| leaked_words_per_min_gated | 0.773 |
| target_frames_synthetic.precision | 0.816 |
| target_frames_synthetic.recall | 0.892 |
| target_frames_synthetic.f1 | 0.852 |
| target_frames_real.precision | 0.978 |
| target_frames_real.recall | 0.948 |
| target_frames_real.f1 | 0.963 |

## Not measured

- chunk_compute_ms: offline (whole file)

## Notes

- Params = MarbleNet VAD 91,378 + TitaNet-L 25,325,040 + MSDD decoder 3,422,039.
- Target pick: every speaker with cosine >= tau = 0.361 (EER point on clean trials). Each speaker embedded with the pipeline's TitaNet on up to 20 s of its non-overlapped audio; enrollment embedded with the same model.
- Speaker count automatic (max 8); MSDD gives overlap-aware output (max 2 overlapping speakers).
- Each file is written to a temp 16 kHz wav because NeuralDiarizer takes a file path (included in timing).
