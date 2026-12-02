from _sortformer import SortformerStream

META = {"speakers": 'up to 4', "name": 'Streaming Sortformer 4spk v2.1', "kind": 'stream', "approach": 'gate', "device": 'cuda', "gpu_mb": 1500,
        "latency": '0.32-1.04 s', "diarize": True,
        "modes": {"hard": {"mode": "target speaker (enrollment)"}, "soft": {"mode": "diarize all speakers (no enrollment)"}}, "license": 'NVIDIA Open Model License', "about": '4-speaker streaming diarizer; enrollment fed first.',
        "options": {"mode": {"label": "mode", "type": "select", "default": "target speaker (enrollment)",
                             "choices": ["target speaker (enrollment)", "diarize all speakers (no enrollment)"],
                             "help": "diarize all: each speaker gets a colour on the timeline; no enrollment needed"},
                    "config": {"label": "latency mode", "type": "select", "default": "low", "choices": ["ultra_low", "low", "offline"]},
                    "threshold": {"label": "activity threshold", "type": "number", "min": 0.05, "max": 0.95, "step": 0.05, "default": 0.5},
                    "gap_s": {"label": "silence after enrollment (s)", "type": "number", "min": 0.0, "max": 2.0, "step": 0.1, "default": 0.3}}}

class Adapter(SortformerStream):
    REPO, FAMILY, CONFIG, FMT, NAME = 'nvidia/diar_streaming_sortformer_4spk-v2.1', 'v2.1', 'low', 'nemo', 'Streaming Sortformer 4spk v2.1'
