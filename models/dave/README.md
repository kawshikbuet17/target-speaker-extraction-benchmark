# DAVE

A meeting audio-visual enhancement model (TIGER-M audio backbone, about 2.56M params, per the xlsx). The video is used only to decide which separated stream belongs to which face; the audio backbone never sees it.
Approach: extract (audio + video).
- Source: https://huggingface.co/TaurenMountain/DAVE (rev `5b7374d`; ships `inference.py` and `model/real_avse_tiger_m.ckpt`)
- License: Apache-2.0 (HF card) (commercial use: yes)

## Status: docs-only (needs video)
The target identity comes from video. Our test set and use case are audio-only with a voice enrollment, so the identity step can't run. Not run.

## Related rows that ran
The audio side is a TIGER separator: TIGER itself was benchmarked as Separate + pick with an ECAPA enrollment pick (row 4).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
