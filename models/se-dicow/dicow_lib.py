"""SE-DiCoW (BUT-FIT, DiCoW + self-enrollment cross-attention) as a target-speaker ASR.

The pipeline is adapted from BUTSpeechFIT/DiCoW `pipeline.py` (commit 801e213, Apache-2.0):
  - no gradio; the diarization is passed in (DiariZen-Large output from ../diarizen) instead of run inside,
  - the resampled copy is written to a temp folder, not next to the input.
Self-enrollment (best 30 s target-only window from the conversation itself) is kept as in pipeline.py.
STNO masks (silence / target / non-target / overlap, 50 Hz) and decoding are unchanged.
The target speaker is the DiariZen speaker picked with the enrollment (../diarizen, best cosine).
"""
from __future__ import annotations

import os
import re
import tempfile

import numpy as np
import soundfile as sf
import torch
from transformers.pipelines.automatic_speech_recognition import AutomaticSpeechRecognitionPipeline

from tsebench_common.paths import repo_root

REPO = "BUT-FIT/SE-DiCoW"
REV = "470fce9ffff844dd53a27751cdf6c6df9efecb39"
SR = 16000


class Diarization:
    """Minimal stand-in for a pyannote Annotation: labels() and label_timeline(label) -> [(start, end)]."""

    def __init__(self, segs):
        self.segs = [(float(s), float(e), str(k)) for s, e, k in segs]

    def labels(self):
        return sorted({k for _, _, k in self.segs})

    def label_timeline(self, lab):
        return [(s, e) for s, e, k in self.segs if k == lab]


def max_ones_window(tensor: torch.Tensor, window_size: int = 30):
    """From the DiCoW repo's pipeline.py."""
    kernel = torch.ones(window_size, dtype=torch.float32, device=tensor.device).view(1, 1, -1)
    window_sums = torch.nn.functional.conv1d(tensor.view(1, 1, -1), kernel).flatten()
    max_start = torch.argmax(window_sums).item()
    return max_start, window_sums[max_start].item(), tensor[max_start:max_start + window_size]


class DiCoWPipeline(AutomaticSpeechRecognitionPipeline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.type = "seq2seq_whisper"
        self.diarization = None  # set before each call

    def _sanitize_parameters(self, *args, **kwargs):
        # DiCoW's config model_type is not "whisper", so the base class would take it for a CTC model
        self.type = "seq2seq_whisper"
        return super()._sanitize_parameters(*args, **kwargs)

    def get_diarization_mask(self, per_speaker_samples, audio_length):
        diarization_mask = torch.zeros(len(per_speaker_samples), audio_length)
        for i, speaker_samples in enumerate(per_speaker_samples):
            for start, end in speaker_samples:
                diarization_mask[i, round(start * 50):round(end * 50)] = 1
        return diarization_mask

    @staticmethod
    def get_stno_mask(diar_mask, s_index):
        non_target_mask = torch.ones((diar_mask.shape[0],), dtype=torch.bool)
        non_target_mask[s_index] = False
        sil_frames = (1 - diar_mask).prod(axis=0)
        anyone_else = (1 - diar_mask[non_target_mask]).prod(axis=0)
        target_spk = diar_mask[s_index] * anyone_else
        non_target_spk = (1 - diar_mask[s_index]) * (1 - anyone_else)
        overlapping_speech = diar_mask[s_index] - target_spk
        return torch.stack([sil_frames, target_spk, non_target_spk, overlapping_speech], axis=0)

    def preprocess(self, inputs, chunk_length_s=0, stride_length_s=None):
        generator = super().preprocess(inputs, chunk_length_s=chunk_length_s, stride_length_s=stride_length_s)
        samples = next(generator)
        per_speaker_samples = [self.diarization.label_timeline(s) for s in self.diarization.labels()]
        diarization_mask = self.get_diarization_mask(per_speaker_samples, samples["input_features"].shape[-1] // 2)
        stno = [self.get_stno_mask(diarization_mask, i) for i in range(len(per_speaker_samples))]
        samples["stno_mask"] = torch.stack(stno, axis=0).to(samples["input_features"].device,
                                                             dtype=samples["input_features"].dtype)
        samples["input_features"] = samples["input_features"].repeat(len(per_speaker_samples), 1, 1)
        samples["attention_mask"] = torch.ones(samples["input_features"].shape[0], samples["input_features"].shape[2],
                                               dtype=torch.bool, device=samples["input_features"].device)
        samples.pop("num_frames", None)
        if getattr(self.model.config, "use_enrollments", False):
            # as in pipeline.py: one 30 s self-enrollment window per speaker (where that speaker talks alone most)
            n = 30 * 50
            ef, ea, es = [], [], []
            for idx, stno_mask in enumerate(samples["stno_mask"]):
                st, _, _ = max_ones_window(stno_mask[1], window_size=n)
                ef.append(samples["input_features"][idx][:, st * 2:st * 2 + n * 2])
                ea.append(samples["attention_mask"][idx][st * 2:st * 2 + n * 2])
                es.append(stno_mask[:, st:st + n])
            samples["enrollments"] = {"input_features": torch.stack(ef, 0), "attention_mask": torch.stack(ea, 0),
                                      "stno_mask": torch.stack(es, 0)}
        yield samples

    def _forward(self, model_inputs, return_timestamps=False, **generate_kwargs):
        attention_mask = model_inputs.pop("attention_mask", None)
        model_inputs.pop("stride", None)
        model_inputs.pop("segment_size", None)
        is_last = model_inputs.pop("is_last")
        inputs = model_inputs.pop("input_features")
        if return_timestamps:
            generate_kwargs["return_timestamps"] = return_timestamps
            generate_kwargs["input_features"] = inputs
        tokens = self.model.generate(attention_mask=attention_mask, **generate_kwargs, **model_inputs)
        return {"is_last": is_last, "tokens": tokens, **model_inputs}

    def postprocess(self, model_outputs, decoder_kwargs=None, return_timestamps=None, return_language=None):
        per_spk = self.tokenizer.batch_decode(model_outputs[0]["tokens"], decode_with_timestamps=True,
                                              skip_special_tokens=True)
        return {"per_spk_outputs": per_spk}


def _lower_upper_map(tokenizer):
    """As in the DiCoW repo's inference.py."""
    tokenizer.upper_cased_tokens = {}
    vocab = tokenizer.get_vocab()
    for token, index in vocab.items():
        if len(token) < 1:
            continue
        if token[0] == "Ġ" and len(token) > 1:
            low = token[0] + token[1].lower() + (token[2:] if len(token) > 2 else "")
        else:
            low = token[0].lower() + token[1:]
        if low != token and vocab.get(low) is not None:
            tokenizer.upper_cased_tokens[vocab[low]] = index


def load(device: str, repo: str = REPO, rev: str = REV):
    from transformers import AutoFeatureExtractor, AutoModelForSpeechSeq2Seq, AutoTokenizer

    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, revision=rev, trust_remote_code=True)
    fe = AutoFeatureExtractor.from_pretrained(repo, revision=rev)
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    _lower_upper_map(tok)
    model.set_tokenizer(tok)
    dev = torch.device("cuda:0" if device == "cuda" else "cpu")
    return DiCoWPipeline(model, feature_extractor=fe, tokenizer=tok, device=dev)


_TS = re.compile(r"<\|(\d+\.\d+)\|>")


def parse_segments(text: str):
    """'<|0.00|> words <|3.20|><|3.20|> more <|5.00|>' -> [(start, end, words)]. Timestamps are absolute seconds."""
    out, parts = [], _TS.split(text)
    # parts: [pre, t0, txt, t1, txt, t2, ...]
    times = [float(x) for x in parts[1::2]]
    txts = parts[2::2]
    for i in range(len(times) - 1):
        w = txts[i].strip()
        if w:
            out.append((times[i], times[i + 1], w))
    if not out and _TS.sub("", text).strip():
        out.append((None, None, _TS.sub("", text).strip()))
    return out


def run(pipe, x: np.ndarray, diar_segs, target: str):
    """Returns target transcript, words [[word, speaker, start, end]] for all speakers, and the target index."""
    d = Diarization(diar_segs)
    labels = d.labels()
    if target not in labels:
        return "", [], None
    pipe.diarization = d
    tmp = repo_root() / "cache" / "tmp_dicow"
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        p = os.path.join(td, "mix.wav")
        sf.write(p, x, SR)
        out = pipe(p, return_timestamps=True)
    words, target_text = [], []
    for i, txt in enumerate(out["per_spk_outputs"]):
        lab = labels[i]
        for st, en, w in parse_segments(txt):
            ws = w.split()
            step = ((en - st) / max(1, len(ws))) if st is not None else 0.0
            for j, word in enumerate(ws):
                a = None if st is None else round(st + j * step, 3)
                b = None if st is None else round(st + (j + 1) * step, 3)
                words.append([word, lab, a, b])
            if lab == target:
                target_text.append(w)
    return " ".join(target_text), words, labels.index(target)
