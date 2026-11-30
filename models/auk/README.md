# AuK (not run)

Tencent Hunyuan's audio generation and editing model. It edits audio from a text instruction and has a "target speaker extraction" recipe.
Approach: extract (generative foundation model).
- Source: https://github.com/Tencent-Hunyuan/AuK (commit `1f3eb53`), weights https://huggingface.co/tencent/AuK (rev `790742b`) and `tencent/AuK-Flash`
- License: MIT (commercial use: yes)
- Params: not stated. Download 6.8 GB for each variant.

## Status: blocked (does not fit this GPU, and not enrollment-based)
- **VRAM.** The README reports 24.8–25.0 GiB peak VRAM, and 16.75–16.98 GiB with `--cpu_offload` (bf16, on an A800). The benchmark T4 has 15 GB and no bf16 support. The 24 GB GPU on this machine is used by others and is off limits.
- **Wrong kind of target.** Its TSE recipe picks the speaker by **what they say**: "Keep only the speaker who says "{content}" and remove all other speakers." (docs/COOKBOOK.md §5.4). Our pipeline needs the speaker picked by a **voice enrollment**, before we know what they say. So even on a bigger GPU it would not test the use case.

## What would unblock it
A GPU with at least 17 GB free (ideally 24 GB+, bf16), and a way to condition on a reference voice instead of a transcript. The README's 5 s reference-audio input is for voice cloning in generation, not checked for extraction.

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
