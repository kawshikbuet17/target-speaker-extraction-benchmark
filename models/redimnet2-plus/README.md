# ReDimNet2+

ReDimNet2-B6 speaker embedding re-trained for robustness to telephony codecs, compression, noise and reverb (7 corpora, ~8.7k h). 192-dim embeddings.
Approach: speaker embedding.
- Source: https://huggingface.co/lab260/redimnet2-plus (rev `fd45d19`), code: https://github.com/lab260ru/redimnet2-plus (commit `2a8d6db`)
- License: Apache-2.0 weights, MIT code (commercial use: yes)
- Params: 12,394,784 (measured)

## Requirements
GPU or CPU. Python 3.11. Checkpoint 100.5 MB (the FSDP checkpoint holds the whole training model). `setup.sh` clones the code repo into `repo/` (267 MB; it includes training material).

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input segment.wav --enroll enroll.wav --output emb.npy --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --out results/
python benchmark.py --testset ../../data --device cpu --threads 1 --no-quality --limit 40 --out results/cpu/ --outputs outputs_cpu/
python ../../scripts/score.py --model-dir .
```

## Results
Test set `tsebench-v1`. Tesla T4, fp32.

| Metric | Value |
|---|---|
| EER clean (12,720 trials) | 0.00% (minDCF 0.000) |
| EER hard (792 trials, 49 target) | 6.1% (minDCF **0.143**) |
| RTF T4 | 0.0129 |
| RTF CPU, 1 thread (40 utterances) | 0.427 |
| Algorithmic latency | segment length (one embedding per segment; 3–8 s here) |
| Load time | 1.28 s |
| Peak GPU memory | 1,762 MB |
| Peak RAM | 1,197 MB (GPU run), 2,125 MB (CPU run) |

## Notes
- On the hard trials (noisy, overlapped crops) it has the best minDCF of all embeddings tested (0.14, against 0.20–0.41). Its EER (6.1%) is level with the best, within the noise of 49 target trials. This matches its robustness training.
- **The model card has two errors:**
  - `config.json` says `return_2d_output: false`, but the checkpoint only loads (strictly) with `return_2d_output=True`.
  - The README's 64-mel torchaudio frontend does not fit the network. The model's own 72-mel frontend (`spec_frontend`) works: same-speaker cosine 0.75 against 0.11 for different speakers.
- Same compute as ReDimNet2-B6, which is heavy on CPU (RTF 0.43 with 1 thread).
- Not tested: phone-call / codec-degraded trials, which are what it was trained for. Our hard set is noise and overlap, not codecs.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
