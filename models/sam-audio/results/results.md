# Results: SAM-Audio base-tv (enrollment span prompt, fp16)

- Status: skipped (full run not done: the shared T4 was in use by another session (OOM); one-file tests show it extracts the wrong speaker)
- Device: None (None), precision None, CPU threads None
- Test set: None (None items, manifest None)
- Variants tested: facebook/sam-audio-base-tv @ ab0acdd, sam-audio @ bb4c699, fp16, 1 candidate
- Params: 3571245384 (measured)  Disk: 14742.99 MB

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

- all: full test set not run (owner decision after OOM caused by another session's jobs on the T4)

## Notes

- One-file tests on syn_009 (T4, fp16): fits at 9.9 GB peak; 4.3-12.7 s for 11.2 s of audio.
- Enrollment span ('+' anchor) + text 'a person speaking': output vs user -41.2 dB (other runs -24.7, -36.2), vs the interfering speaker +7.1 dB -> it extracts the wrong speaker.
- Text 'speech' only: output vs mixture +12.7 dB, vs user 4.5 dB (mixture 5.0) -> keeps everyone.
