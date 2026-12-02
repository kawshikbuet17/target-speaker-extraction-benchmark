from _base import Base, mask_audio
from _generic import need_enroll

META = {"speakers": 'no fixed limit (clustering)', "name": 'WhisperX + community-1 (TS-ASR)', "kind": 'offline', "approach": 'ts-asr', "device": 'cuda', "gpu_mb": 5600,
        "latency": 'whole segment', "license": 'BSD-2 / CC-BY-4.0', "about": 'Whisper large-v3-turbo + alignment + diarization; keeps the words of the enrollment speaker. Needs HF_TOKEN.',
        "options": {}}

class Adapter(Base):
    def __init__(self, device):
        super().__init__(device)
        import wx_lib as W
        self.w = W.WX(device)
        self.info = {"name": META["name"], "kind": "offline", "approach": "ts-asr", "needs_enroll": True}

    def offline(self, x):
        text, words, sims, tgt = self.w.run(x, need_enroll(self))
        segs = [[round(s, 3), round(e, 3)] for w, k, s, e in words if k == tgt and s is not None]
        return {"transcript": text, "words": [list(w) for w in words], "sims": sims, "target": str(tgt),
                "segments": segs, "audio": mask_audio(x, segs)}
