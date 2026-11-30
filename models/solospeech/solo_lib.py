"""SoloSpeech (cascaded generative TSE: VAE compressor -> latent diffusion extractor -> GeCo corrector), following the
repo's scripts/test_v2.py (commit dae8bec): 200 DDIM steps, 4 candidates reranked by ECAPA-TDNN similarity to the
enrollment, then one Fast-GeCo correction step. Long inputs are cut into windows (crossfaded) because the repo's
long-audio script needs an external diarization-based chunking.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import snapshot_download

from tsebench_common.paths import repo_root

REPO = "OpenSound/SoloSpeech-models"
REV = "a20eb37"
ECAPA = "yangwang825/ecapa-tdnn-vox2"
SR = 16000


def files():
    return snapshot_download(REPO, revision=REV)


class Solo:
    def __init__(self, device: str, steps: int = 200, candidates: int = 4, seed: int = 42):
        from diffusers import DDIMScheduler
        from speechbrain.pretrained.interfaces import Pretrained
        from solospeech.corrector.fastgeco.model import ScoreModel
        from solospeech.model.solospeech.conditioners import SoloSpeech_TSE
        from solospeech.vae_modules.autoencoder_wrapper import Autoencoder

        class Encoder(Pretrained):  # as in test_v2.py
            MODULES_NEEDED = ["compute_features", "mean_var_norm", "embedding_model"]

            def encode_batch(self, wavs, wav_lens=None):
                if len(wavs.shape) == 1:
                    wavs = wavs.unsqueeze(0)
                if wav_lens is None:
                    wav_lens = torch.ones(wavs.shape[0], device=self.device)
                wavs, wav_lens = wavs.to(self.device).float(), wav_lens.to(self.device)
                feats = self.mods.mean_var_norm(self.mods.compute_features(wavs), wav_lens)
                return self.mods.embedding_model(feats, wav_lens)

        if device != "cuda":
            raise SystemExit("SoloSpeech's corrector is hard-wired to CUDA (test_v2.py); run with --device cuda")
        self.dev = "cuda:0"
        d = files()
        cfg = yaml.safe_load(open(os.path.join(d, "config_extractor.yaml")))
        self.ae = Autoencoder(os.path.join(d, "compressor.ckpt"), os.path.join(d, "config_compressor.json"), "stft_vae",
                              quantization_first=True).eval().to(self.dev)
        self.tse = SoloSpeech_TSE(cfg["diffwrap"]["UDiT"], cfg["diffwrap"]["ViT"]).to(self.dev)
        self.tse.load_state_dict(torch.load(os.path.join(d, "extractor.pt"), map_location="cpu")["model"])
        self.tse.eval()
        self.geco = ScoreModel.load_from_checkpoint(os.path.join(d, "corrector.ckpt"), batch_size=1, num_workers=0,
                                                    kwargs=dict(gpu=False))
        self.geco.eval(no_ema=False)
        self.geco.cuda()
        self.sid = Encoder.from_hparams(source=ECAPA, savedir=str(repo_root() / "cache" / "speechbrain" / "ecapa-tdnn-vox2"),
                                        run_opts={"device": self.dev})
        self.sched = DDIMScheduler(**cfg["ddim"]["diffusers"])
        lat = torch.randn((1, 128, 128), device=self.dev)  # as in test_v2.py: resets scheduler dtypes
        _ = self.sched.add_noise(lat, torch.randn_like(lat), torch.randint(0, 1000, (1,), device=self.dev).long())
        self.steps, self.cands, self.seed = steps, candidates, seed

    def params(self) -> dict:
        n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        return {"compressor": n(self.ae), "extractor": n(self.tse), "corrector": n(self.geco),
                "ecapa_rerank": n(self.sid.mods)}

    @torch.no_grad()
    def _diffuse(self, mixture, reference, lengths, ref_lengths):
        g = torch.Generator(device=self.dev).manual_seed(self.seed)
        self.sched.set_timesteps(self.steps)
        x = torch.randn(mixture.shape, generator=g, device=self.dev)
        for t in self.sched.timesteps:
            x = self.sched.scale_model_input(x, t)
            out, _ = self.tse(x=x, timesteps=t, mixture=mixture, reference=reference, x_len=lengths, ref_len=ref_lengths)
            x = self.sched.step(model_output=out, timestep=t, sample=x, eta=0, generator=g).prev_sample
        return x

    @torch.no_grad()
    def extract(self, mix: np.ndarray, enroll: np.ndarray) -> np.ndarray:
        """One window, exactly the test_v2.py path. Returns float32 audio, same length as mix."""
        from solospeech.corrector.geco.util.other import pad_spec

        dev, k = self.dev, self.cands
        ref = torch.tensor(enroll, dtype=torch.float32).unsqueeze(0).to(dev)
        ref, _ = self.ae(audio=ref.unsqueeze(1))
        ref_len = torch.LongTensor([ref.shape[-1]] * k).to(dev)
        mix_wav = torch.tensor(mix, dtype=torch.float32).unsqueeze(0).to(dev)
        m_lat, std = self.ae(audio=mix_wav.unsqueeze(1))
        lengths = torch.LongTensor([m_lat.shape[-1]] * k).to(dev)
        lat = self._diffuse(m_lat.repeat(k, 1, 1).transpose(2, 1), ref.repeat(k, 1, 1).transpose(2, 1), lengths, ref_len)
        # decode candidates one by one (same result as test_v2.py's batched decode; the batched TF-GridNet decoder
        # needs ~9 GB more than the T4 has for a 10 s window x 4 candidates)
        pred = torch.cat([self.ae(embedding=lat[i:i + 1].transpose(2, 1), std=std).squeeze(1) for i in range(k)], 0)
        if k > 1:
            e_pred = self.sid.encode_batch(pred).squeeze()
            e_ref = self.sid.encode_batch(torch.tensor(enroll, dtype=torch.float32)).squeeze()
            pred = pred[torch.argmax(F.cosine_similarity(e_pred, e_ref.unsqueeze(0), dim=1))].unsqueeze(0)
        # corrector (one Fast-GeCo step, as in test_v2.py)
        n = min(pred.shape[-1], mix_wav.shape[-1])
        x, m = pred[..., :n], mix_wav[..., :n]
        norm = m.abs().max()
        x, m = x / norm, m / norm
        geco = self.geco
        X = pad_spec(torch.unsqueeze(geco._forward_transform(geco._stft(x.cuda())), 0))
        M = pad_spec(torch.unsqueeze(geco._forward_transform(geco._stft(m.cuda())), 0))
        t = torch.tensor(0.5, device=M.device)
        sd = geco.sde._std(0.5 * torch.ones((M.shape[0],), device=M.device))
        g = torch.Generator(device=M.device).manual_seed(self.seed)
        Xt = M + torch.randn(M.shape, generator=g, device=M.device, dtype=M.dtype) * sd[:, None, None, None]
        f, gg = geco.sde.sde(Xt, t, M)
        vt = torch.ones(M.shape[0], device=M.device) * t
        dt = t  # test_v2.py: timesteps = linspace(0.5, 0.03, 1) = [0.5]; its only (last) step uses dt = timesteps[-1] = 0.5
        Xt = Xt - (f - gg ** 2 * geco.forward(Xt, vt, M, X, vt[:, None, None, None])) * dt
        y = geco.to_audio(Xt.squeeze(), n)
        y = (y * norm / y.abs().max()).float().cpu().numpy()
        return np.pad(y, (0, max(0, len(mix) - len(y))))[: len(mix)]

    def extract_long(self, mix: np.ndarray, enroll: np.ndarray, win_s: float = 10.0, fade_s: float = 1.0) -> np.ndarray:
        w, f = int(win_s * SR), int(fade_s * SR)
        if len(mix) <= w:
            return self.extract(mix, enroll)
        out = np.zeros(len(mix), np.float32)
        wsum = np.zeros(len(mix), np.float32)
        hop = w - f
        for st in range(0, len(mix), hop):
            seg = mix[st:st + w]
            if len(seg) < SR // 2 and st > 0:
                break
            y = self.extract(seg, enroll)
            y = y * (np.sqrt(np.mean(seg ** 2)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))  # level-match windows
            ramp = np.ones(len(seg), np.float32)
            if st > 0:
                ramp[:f] = np.linspace(0, 1, f, dtype=np.float32)[: len(seg)]
            if st + w < len(mix):
                ramp[-f:] = np.minimum(ramp[-f:], np.linspace(1, 0, f, dtype=np.float32))
            out[st:st + len(seg)] += y * ramp
            wsum[st:st + len(seg)] += ramp
            if st + w >= len(mix):
                break
        y = out / np.maximum(wsum, 1e-6)
        pk = np.abs(y).max()
        return y * (0.99 / pk) if pk > 0.99 else y
