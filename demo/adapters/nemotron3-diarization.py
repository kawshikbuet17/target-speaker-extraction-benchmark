from _sortformer import SortformerStream


META = {"speakers": 'up to 8', "name": "Nemotron 3 Diarization", "kind": "stream", "approach": "gate", "device": "cuda", "gpu_mb": 1200,
        "latency": "0.32-1.04 s", "diarize": True,
        "modes": {"hard": {"mode": "target speaker (enrollment)"}, "soft": {"mode": "diarize all speakers (no enrollment)"}}, "license": "OpenMDW-1.1",
        "options": {"mode": {"label": "mode", "type": "select", "default": "target speaker (enrollment)",
                             "choices": ["target speaker (enrollment)", "diarize all speakers (no enrollment)"],
                             "help": "diarize all: each speaker gets a colour on the timeline; no enrollment needed"},
                    "config": {"label": "latency mode", "type": "select", "default": "low",
                               "choices": ["ultra_low", "very_low", "low", "offline"]},
                    "threshold": {"label": "activity threshold", "type": "number", "min": 0.05, "max": 0.95, "step": 0.05, "default": 0.5},
                    "gap_s": {"label": "silence after enrollment (s)", "type": "number", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.3}}, "about": "Streaming 8-speaker diarizer; enrollment fed first, the user lands on a channel; gate = that channel."}

class Adapter(SortformerStream):
    REPO, FAMILY, CONFIG, NAME = "nvidia/Nemotron-3-Diarization", "nemotron", "low", "Nemotron 3 Diarization (1.04 s)"
