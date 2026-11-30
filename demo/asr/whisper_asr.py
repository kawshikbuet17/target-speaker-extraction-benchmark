"""Live transcript worker for the demo: faster-whisper (default large-v3-turbo, fp16) in the eval/ venv.
offline(x) -> {"words": [[word, start, end, prob]], "text": str}. Times are seconds from the start of x."""
import numpy as np

from _base import SR, Base

META = {"name": "Whisper (live transcript)", "kind": "offline", "approach": "asr", "device": "cuda"}


class Adapter(Base):
    def __init__(self, device, model="large-v3-turbo", language="en", beam=1):
        super().__init__(device)
        import torch  # noqa: F401  (loads cuDNN/cuBLAS for ctranslate2)
        from faster_whisper import WhisperModel

        self.m = WhisperModel(model, device=device, compute_type="float16" if device == "cuda" else "int8")
        self.lang = None if language in ("auto", "", None) else language
        self.beam = int(beam)
        self.info = {"name": f"Whisper {model}", "kind": "offline", "approach": "asr", "needs_enroll": False}

    def offline(self, x):
        x = np.asarray(x, np.float32)
        if len(x) < SR // 5 or np.abs(x).max() < 1e-4:
            return {"words": [], "text": ""}
        segs, info = self.m.transcribe(x, language=self.lang, beam_size=self.beam, temperature=0.0,
                                       condition_on_previous_text=False, vad_filter=False, word_timestamps=True,
                                       no_speech_threshold=0.6)
        words, texts = [], []
        for s in segs:
            if s.no_speech_prob > 0.8 and s.avg_logprob < -1.0:  # likely hallucination on noise
                continue
            texts.append(s.text)
            for w in s.words or []:
                words.append([w.word, round(w.start, 3), round(w.end, 3), round(w.probability, 3)])
        return {"words": words, "text": " ".join(t.strip() for t in texts).strip(), "language": info.language}
