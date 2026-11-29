# 3D-Speaker CAM++ / ERes2Net-base / ERes2NetV2

Speaker embedding models from Alibaba's 3D-Speaker toolkit. In this pipeline they check that a speech segment is the enrolled user.
Approach: speaker embedding. Variants tested:
- `campplus-vox`: CAM++ trained on VoxCeleb (`iic/speech_campplus_sv_en_voxceleb_16k` v1.0.2). This is the main result.
- `eres2net-vox`: ERes2Net-base trained on VoxCeleb (`iic/speech_eres2net_sv_en_voxceleb_16k` v1.0.2).
- `eres2netv2-common`: ERes2NetV2 trained on 200k Mandarin speakers (`iic/speech_eres2netv2_sv_zh-cn_16k-common` v1.0.1). There is no public VoxCeleb ERes2NetV2 checkpoint.

- Source: https://github.com/modelscope/3D-Speaker (commit `065629c`), weights on ModelScope
- License: Apache-2.0 (commercial use: yes)
- Params (measured): CAM++ 7,176,224 · ERes2Net-base 6,610,688 · ERes2NetV2 17,859,632

## Requirements
GPU or CPU. Python 3.10. Checkpoints: 29 MB / 27 MB / 72 MB (in `../../cache/modelscope`). `setup.sh` clones 3D-Speaker into `repo/` for the model code.

## Setup
```bash
bash setup.sh
source .venv/bin/activate
```

## Run
```bash
python run.py --input segment.wav --enroll enroll.wav --output emb.npy --variant campplus-vox --device cuda
```

## Benchmark
```bash
python benchmark.py --testset ../../data --variant campplus-vox --out results/
python benchmark.py --testset ../../data --variant eres2net-vox --out results/eres2net-vox/ --outputs outputs_eres2net-vox/
python benchmark.py --testset ../../data --variant eres2netv2-common --out results/eres2netv2-common/ --outputs outputs_eres2netv2-common/
python benchmark.py --testset ../../data --variant campplus-vox --device cpu --threads 1 --no-quality --limit 40 --out results/campplus-vox_cpu/ --outputs outputs_campplus-vox_cpu/
python ../../scripts/score.py --model-dir .
python ../../scripts/score.py --model-dir . --outputs outputs_eres2net-vox --results results/eres2net-vox
python ../../scripts/score.py --model-dir . --outputs outputs_eres2netv2-common --results results/eres2netv2-common
```

## Results
Test set `tsebench-v1`. GPU: Tesla T4, fp32. RTF = extraction time per second of audio (median of 3). CPU = Xeon E5-2650 v3, 1 thread, 40 utterances.

| Variant | Params | EER clean | EER hard | minDCF hard | RTF T4 | RTF CPU 1 thread | Peak GPU mem | Load time |
|---|---|---|---|---|---|---|---|---|
| CAM++ (VoxCeleb) | 7.2M | 0.00% | 6.1% | 0.40 | 0.0130 | 0.038 | 190 MB | 1.37 s |
| ERes2Net-base (VoxCeleb) | 6.6M | 0.42% | 8.2% | 0.20 | 0.0061 | 0.085 | 306 MB | 0.76 s |
| ERes2NetV2 (zh-cn 200k) | 17.9M | 1.67% | 8.2% | 0.33 | 0.0058 | 0.182 | 588 MB | 0.94 s |

Peak RAM in the GPU runs is about 1.1 GB for each.
- Algorithmic latency: the segment length (one embedding per input segment; 3–8 s utterances here).
- Clean: 12,720 LibriSpeech trials (240 target). Hard: 792 trials (49 target), clean enrollment against noisy mixture crops.

## Notes
- CAM++ is the best fit for a CPU gate: lowest hard-set EER with ReDimNet2-B0, and cheap on CPU (RTF 0.038). It is also the embedding inside Senko and the 3D-Speaker diarization pipeline.
- The hard set has only 49 target trials (1 trial ≈ 2% EER), so the hard EERs here are not clearly different from each other.
- ERes2NetV2 is a Mandarin-trained checkpoint, which likely explains its weaker clean English EER.
- CAM++ looks slower than ERes2Net on the GPU because its many small layers are launch-bound with batch size 1. On CPU, CAM++ is the fastest.
- Not tested: ERes2Net-large, CAM++ zh-en "advanced", and ERes2NetV2 w24s4ep4.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
