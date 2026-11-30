# Speech basics for this project

A guide for engineers who are new to speech processing. It explains the words used in this repo (VAD, embedding, diarization, gate, target speaker extraction, …), how the models work inside, how we measure them, and how to choose one. Each idea links back to models and numbers in this benchmark.

You need: basic signals (sampling), basic ML (encoder, loss, softmax), basic linear algebra (vectors, cosine). Nothing else.

---

## 1. The problem we are solving

A voice bot listens to a caller and sends the audio to Whisper (speech-to-text, ASR). In real calls the mic also hears other people: a colleague, a TV, a second caller. Whisper writes down **everything it hears**, so the bot answers words the user never said.

```
          user  ─┐
 colleague      ─┼─► mic ─► [ ??? ] ─► Whisper ─► text ─► bot
       TV       ─┘
                       keep only the user's voice
```

The `???` box is what this repo benchmarks. It must:
1. know **who the user is** (usually from a few seconds of their voice, the *enrollment*),
2. keep the user's speech and drop the rest,
3. do it **fast** (live calls) and without breaking the user's words.

Raw Whisper on our test mixtures: 31.3% word error rate (synthetic) and 26.5% (real Krisp calls); on clean single-speaker audio it is 2.2%. The best boxes bring that back to 5–10%.

---

## 2. Audio basics in 5 minutes

| Term | Meaning | In this repo |
|---|---|---|
| **Sample rate** | Samples per second. 16 kHz = 16,000 numbers per second of audio. | Everything runs at 16 kHz. Some models are trained at 8 kHz (phone band) and lose everything above 4 kHz. |
| **Frame** | A short slice of audio, usually 10–40 ms, the unit a model looks at. | VADs work on 16–32 ms frames. |
| **STFT / spectrogram** | Cut audio into overlapping frames and take an FFT of each: a picture of *frequency over time*. | Most separation models work on it. |
| **Mel features / fbank** | A spectrogram squashed to ~80 bands spaced like human hearing. Cheaper, standard input for speaker and ASR models. | Embedding models, Sortformer, Whisper. |
| **Mask** | A 0–1 weight per time-frequency cell: "keep this much of this cell". Multiply the mixture's spectrogram by the mask, then invert it back to audio. | How most extractors produce output. |
| **dBFS** | Loudness relative to the maximum (0 dBFS = full scale). Speech is around −20 to −30, silence below −50. | The demo's pause trigger uses −45 dBFS as "silent". |

```
waveform ─► frames (25 ms, step 10 ms) ─► FFT per frame ─► spectrogram ─► mel bands ─► model
```

---

## 3. The building blocks

### 3.1 VAD: Voice Activity Detection
**Question:** "Is anyone speaking in this frame?" Output: a probability per frame (0…1), then a threshold (e.g. 0.5) turns it into speech/no-speech segments.

- Tiny and fast (TEN-VAD 75K params, Silero 0.25M; both run on CPU at <1 ms per frame).
- **Does not know who is speaking.** A VAD alone can't remove a second speaker.
- Use: cut silence before ASR, start/stop recording, find pauses.

Rows: Silero VAD, TEN-VAD, FireRedVAD, pyannote segmentation-3.0 (as VAD).

### 3.2 Speaker embedding (voiceprint)
**Question:** "What does this voice sound like?" A network turns a speech segment (1–10 s) into a fixed vector (192–512 numbers) called an **embedding** (older names: *x-vector*, *d-vector*). The same person gives nearby vectors; different people give distant ones.

```
segment ─► fbank ─► CNN/TDNN encoder ─► pooling over time ─► 192-d vector  e
enrollment ──────────────────────────────────────────────►            e_ref
similarity = cosine(e, e_ref)   (1.0 = same direction, 0 = unrelated)
```

- **Training:** classify thousands of speakers (VoxCeleb has ~7,000) with a margin loss (AAM-softmax). After training, drop the classifier and keep the vector before it.
- **Verification:** "same speaker?" = cosine above a threshold.
- **EER** (equal error rate): the threshold where false accepts = false rejects. Lower is better. **minDCF**: cost when false accepts are much worse than misses.
- Weak spots: very short segments (<1 s), overlap (two voices in one segment), and a different mic or channel than the enrollment.

Rows: CAM++, ERes2Net, WeSpeaker ResNet34 / SimAM, ECAPA-TDNN, TitaNet-L (best hard-set EER here: 2.3%), ReDimNet2, ECAPA2.

### 3.3 Speaker verification gate (VAD + embedding)
The simplest target-speaker system: a VAD finds speech, each speech block is embedded and compared with the enrollment, and blocks above the threshold pass to ASR.

```
mic ─► VAD ─► speech blocks ─► embed ─► cosine vs enrollment ≥ τ ? ─► pass / drop ─► Whisper
```

- Cheap and easy to understand.
- Fails on **overlap**: a block containing both people gets one score for both.
- Needs blocks of ~1 s, so it adds about 1 s of delay.

Row: "VAD + speaker-verification gate (DIY)". In the demo, any embedding model shows this as a live "similarity to enrollment" curve.

### 3.4 Speaker diarization: "who spoke when"
**Question:** "Split the recording into speakers: A from 0–3 s, B from 2.5–6 s, …" Diarization doesn't know *names*; it only says speaker 1, speaker 2.

**Classic pipeline (clustering):**
```
audio ─► segmentation (who-is-active per frame, short windows)
      ─► embeddings for each local speaker
      ─► clustering (group embeddings of the same voice: AHC / spectral / VBx)
      ─► timeline: [(0.0, 3.1, spk0), (2.5, 6.0, spk1), ...]
```
Examples: pyannote 3.1 / community-1, NeMo cascaded (TitaNet + MSDD), 3D-Speaker, sherpa-onnx, Senko, DiariZen. Clustering needs the whole file (or a long buffer), so these are **offline**.

**End-to-end neural diarization (EEND):** one network outputs, per frame, a probability for each of N speaker slots, including overlap. The hard part is the **permutation problem**: which slot is which speaker? EEND models solve it with special training (permutation-invariant loss).

**Sortformer** (NVIDIA; Nemotron 3 Diarization, Streaming Sortformer v2.1 and the 8-speaker fine-tunes) orders slots by **arrival time**: the first person to speak goes to slot 0. In streaming mode it keeps a **speaker cache** (summary of each speaker so far) plus a **FIFO** of recent frames, so identities stay stable over a long call.

**Turning diarization into a target-speaker gate (this repo's trick):**
- **Enrollment pick** (offline diarizers): diarize, embed each speaker, keep the one closest to the enrollment.
- **Enrollment prefeed** (streaming diarizers): play the enrollment clip *first*, then the live audio. Thanks to arrival order, the user lands on slot 0; that slot's activity is the gate. We measured that the user stayed on slot 0 in 34/34 files with Nemotron 3.

```
[ enrollment 4 s ][ 0.3 s silence ][ live call ... ] ─► Sortformer ─► slot 0 = user ─► gate
```

### 3.5 Gate vs extraction: two ways to "keep the user"
| | **Gate** | **Extraction** |
|---|---|---|
| What it does | Decides *when* the user is talking; passes the original audio in those moments, silence otherwise. | Rebuilds the user's voice *at every moment*, even under another voice. |
| Overlap (both talk at once) | Passes both voices (can't separate). | Can keep only the user's voice. |
| Risk | Cuts the user's words at the edges or in overlap. | Distorts the voice, removes words, or (generative models) invents sounds. |
| Typical models | VAD + verification, diarizers (Nemotron 3, pyannote, DiariZen) | VoxLock, REAL-TSE, WeSep, USEF, SpeakerBeam |

Whisper is robust to small gaps but sensitive to a second voice, so both styles help. The benchmark shows which one wins on which data.

### 3.6 Speech separation (and "separate + pick")
**Question:** "Split a mixture into N clean tracks, one per speaker." No enrollment: the model doesn't know which track is the user, so you **pick** the track closest to the enrollment with an embedding model. The permutation problem appears again: the training loss tries every track-to-speaker assignment and keeps the best (PIT, permutation-invariant training).

Rows: TIGER, pyannote speech-separation-ami (joint diarization + separation).

### 3.7 Target speaker extraction (TSE)
**Question:** "Given the enrollment, output only that person's voice." It's separation *conditioned* on who you want, so there's no picking step.

```
mixture ─► encoder ──────────────┐
                                  ├─► fuse (multiply / concat / attention) ─► separator blocks ─► mask ─► decoder ─► user's voice
enrollment ─► speaker encoder ─► cue ┘
```

- **Speaker cue:** an embedding (SpeakerBeam, WeSep spk_emb), a time-frequency map of the enrollment (REAL-TSE *tfmap*), or attention between enrollment and mixture frames (USEF).
- **Separator:** Conv-TasNet / SpEx+ (time-domain convolutions), BSRNN (band-split RNN), TF-GridNet (time-frequency attention).
- **Causal vs non-causal:** a *causal* model only looks at the past (plus a tiny lookahead), so it can stream. Non-causal models see the whole file and are usually better but offline.
- **Training data matters most:** models trained only on clean read speech (WSJ0-2mix) failed on our real calls (ClearerVoice SpEx+, Krisp WER 88%; TD-SpeakerBeam). Models trained on varied data held up (REAL-TSE tfmap: Krisp 7.7%; VoxLock: 9.6%).
- **Generative TSE** (SoloSpeech, SAM-Audio, AuK) synthesizes a new waveform. It can sound clean but may *hallucinate* sounds that Whisper then transcribes, and it is slow.

Rows: VoxLock, REAL-TSE causal, WeSep, USEF-TSE, TD-SpeakerBeam, ClearerVoice, SoloSpeech, SAM-Audio.

### 3.8 Speech enhancement / noise suppression
Removes **noise** (fans, traffic, keyboard), not other people. Some "voice isolation" products also suppress background voices without any enrollment, by keeping the dominant near-field voice. Rows: DeepFilterNet3 (noise only), Hush (no enrollment; Krisp leakage 1.5 words/min, but it hurt the synthetic set).

### 3.9 Target-speaker ASR (TS-ASR)
Skip the audio step: an ASR model takes the mixture plus a hint about the target speaker and writes only their words.
- **DiCoW / SE-DiCoW:** Whisper with extra layers that read a per-frame mask (silence / target / non-target / overlap) from a diarizer.
- **Multitalker Parakeet:** one ASR instance per speaker, guided by Sortformer's speaker activity.
- **WhisperX:** transcribe first, diarize, then assign each word to a speaker.

These replace Whisper rather than sitting in front of it, which matters if Whisper is already fixed in production.

---

## 4. Streaming words: latency and real time

| Term | Meaning |
|---|---|
| **Chunk** | How much new audio the model processes per step (e.g. 40 ms for VoxLock, 720 ms for Nemotron "low"). |
| **Lookahead / right context** | Future audio the model waits for before deciding about a frame. |
| **Algorithmic latency** | Delay built into the design = chunk + lookahead (VoxLock 64 ms; Nemotron low 1.04 s, ultra_low 0.32 s). It doesn't depend on hardware. |
| **Compute per chunk** | Time to process one chunk on a given machine. **Real time** means it is shorter than the chunk itself. |
| **First-output latency** | From the first audio to the first output = algorithmic latency + compute. |
| **RTF** (real-time factor) | Processing time ÷ audio length. 0.1 = 10× faster than real time. **RTFx** = 1/RTF. |
| **Offline** | Needs the whole recording (clustering diarizers, non-causal extractors). Usable as a second pass, or on pauses (the demo's pause trigger). |

Rule of thumb for a voice bot: front ends under ~100 ms feel instant. 0.3–1 s is fine if the bot waits for the user to finish anyway (end-of-turn detection usually waits ~0.5–1 s).

---

## 5. How we measure (and what the numbers mean)

| Metric | Used for | Meaning |
|---|---|---|
| **WER** (word error rate) | everything | (substitutions + deletions + insertions) ÷ reference words, after the same Whisper (large-v3-turbo, fixed settings) reads the processed audio. Lower is better. We also report the **median per file**, because one bad file can dominate the total. |
| **Leaked words / min** | Krisp calls | Words Whisper writes while *only the background person* is talking. Measures how much of the other voice gets through. |
| **SI-SDR / SI-SDRi** | extractors | Scale-invariant signal-to-distortion ratio of the output against the clean target, in dB. *i* = improvement over the mixture. +8 dB is a big gain; negative means worse than doing nothing. |
| **Frame F1** | gates | Precision / recall of "user active" frames against the truth. |
| **EER / minDCF** | embeddings | See §3.2. |
| **Channel-0 drift** | streaming diarizers with prefeed | How often the user did *not* land on slot 0. |

Test data: 24 synthetic LibriSpeech mixtures (clean read speech, 1–2 interferers, controlled loudness) and 10 real Krisp calls (work, call center, phone). Synthetic data tells you about overlap; Krisp tells you about real life. A model must do well on **both**.

---

## 6. Common failure modes (seen in this benchmark)

- **Domain mismatch:** a model trained on one kind of data (clean, 8 kHz, Mandarin, Korean, meetings) breaks on another. Always test on audio like yours.
- **Overlap:** gates pass both voices; extractors may drop the user's words.
- **Short or mismatched enrollment:** 2 s from another mic is much worse than 6 s from the call itself.
- **Slot or identity drift:** a streaming diarizer moves the user to another slot mid-call (we saw this with two 8-speaker fine-tunes).
- **Too-similar voices:** two speakers with nearly equal similarity to the enrollment, so the pick goes wrong.
- **Hallucination:** Whisper writes text on silence or noise; generative extractors make it worse.
- **Speed on the real machine:** our T4 throttles itself when hot (300 MHz instead of 1,590 MHz). Always time on the deployment hardware.

---

## 7. How to choose a model

### Step 1: answer five questions
```
1. Do you have an enrollment (a few seconds of the user's voice)?
      no  ─► enhancement / "dominant voice" isolation, or diarize-all + pick the main speaker
      yes ─► gate, extractor or TS-ASR
2. Latency budget?        < 100 ms ─► causal extractor (VoxLock, REAL-TSE causal)
                          ~1 s     ─► streaming diarizer gate (Nemotron 3, Sortformer)
                          offline  ─► clustering diarizer / non-causal extractor / TS-ASR
3. Hardware?              CPU only ─► VoxLock int8, sherpa-onnx, small VADs/embeddings
                          GPU      ─► everything else
4. Can you replace the ASR?  no  ─► front end (gate / extractor) in front of Whisper
                              yes ─► TS-ASR (DiCoW, multitalker Parakeet) is an option
5. License?               check commercial use: CC BY-NC (DiariZen, USEF, ECAPA2, SoloSpeech) = not for products
```

### Step 2: shortlist from this benchmark (Krisp = real calls)
| Need | First pick | Why | Watch out |
|---|---|---|---|
| Live gate in front of Whisper, GPU | **Nemotron 3 Diarization** + enrollment prefeed | Best streaming result: synthetic 10.7%, Krisp 5.6%, user on slot 0 in 34/34 files | 1.04 s latency (0.32 s mode exists); needs a GPU |
| Lowest latency, keep only the user's voice | **REAL-TSE tfmap_context_causal_100** | Krisp 7.7%, causal, 32 ms; Apache-2.0 | No streaming loop in the repo yet (VoxLock is one) |
| CPU-only product | **VoxLock int8** | Krisp 9.6%, 64 ms, ONNX on CPU | Needs ~4 threads on our old Xeon to keep up |
| Best accuracy, offline second pass | **DiariZen-Large** gate | Krisp 5.7% | Non-commercial weights; 13.5 GB GPU |
| Heavy overlap | **Sortformer v2.1** gate | Best synthetic WER of all (7.3%) | Weaker on Krisp (10.1%) |
| Building your own gate | **TitaNet-L** embeddings + a VAD | Best hard-set EER (2.3%), CC-BY-4.0 | Gate can't handle overlap |

### Step 3: verify on your own audio
Use the demo (`demo/README.md`): record an enrollment, talk with a colleague, and compare the top 3 with the live transcript on. Then run the benchmark on 20–50 of your own calls.

---

## 8. How companies use these ideas

Public examples of the same building blocks in products (from vendor docs and papers; implementation details are not public and not verified here):

| Company / product | What it does | Building block | Source |
|---|---|---|---|
| **Microsoft Teams: voice isolation** | Keeps your voice and removes other voices and noise in calls. You record a short voice profile (≈30 s, stored on your device). | Personalized speech enhancement = target speaker extraction with an enrollment | [Microsoft Learn](https://learn.microsoft.com/en-us/microsoftteams/voice-isolation), [Teams blog](https://techcommunity.microsoft.com/blog/microsoftteamssupport/teams-meetings-voice-isolation-help-your-voice-stand-out/4524496) |
| **Google: VoiceFilter-Lite** | On-device model that keeps only the enrolled user's speech before streaming speech recognition; 2.2 MB, 25% WER gain on overlapping speech (paper). | Speaker-conditioned separation on ASR features, using a d-vector | [Google Research blog](https://research.google/blog/improving-on-device-speech-recognition-with-voicefilter-lite/), [arXiv 2009.04323](https://arxiv.org/pdf/2009.04323) |
| **Krisp: background voice cancellation / Voice Isolation** | Removes voices of other people in the room on calls; a Voice Isolation API sits in front of speech-to-text for voice agents. | Voice isolation (dominant / target voice); Krisp also published the benchmark set we use | [Krisp (archived product page)](https://webcf.waybackmachine.org/web/20230323214851/https://krisp.ai), [third-party review](https://apidog.com/blog/krisp-voice-isolation-review-fixing-the-second-voice-problem-in-voice-ai-agents/) |
| **Amazon Alexa: Voice ID / voice profiles** | Recognises household members after reading ~10 phrases; personalises answers and limits purchases. | Speaker verification / identification with embeddings | [Alexa developer blog](https://developer.amazon.com/en-US/blogs/alexa/alexa-skills-kit/2019/10/recognize-voices-and-personalize-your-skills), [TechRadar](https://techradar.com/news/amazons-alexa-can-now-recognize-individual-voices-and-users) |
| **Soniox: speech-to-text with diarization** | Real-time transcription where every token carries a speaker label (the style the demo copies). | Streaming ASR + streaming diarization | [Soniox docs](https://soniox.com/docs/stt/concepts/speaker-diarization) |
| **pyannoteAI** | Hosted diarization API (Precision-2), built by the authors of the open-source pyannote models we benchmark. | Clustering diarization | [pyannoteAI models](https://www.pyannote.ai/md/models) |
| **NVIDIA: NeMo** | Open-source toolkit with Sortformer, TitaNet and MSDD, the models behind several rows here. | Diarization, embeddings, TS-ASR | [Nemotron 3 Diarization card](https://huggingface.co/nvidia/Nemotron-3-Diarization) |

What this tells us: products that need **one known user** (Teams, VoiceFilter-Lite, Alexa) use an **enrollment** + embedding. Products that must handle **anyone** (Soniox, pyannoteAI) use **diarization**. Call products (Krisp) remove **background voices** in front of ASR, which is exactly our use case.

---

## 9. Glossary

| Word | Short meaning |
|---|---|
| ASR / STT | Speech-to-text (Whisper here) |
| Enrollment | A few seconds of the target user's voice |
| Target speaker | The user we want to keep |
| Interferer | Any other voice |
| VAD | Is anyone speaking? (per frame) |
| Embedding / voiceprint / x-vector / d-vector | A vector describing a voice |
| Cosine similarity | How close two embeddings are (−1…1) |
| Verification | Is this the enrolled person? |
| Diarization | Who spoke when (anonymous speakers) |
| Clustering | Grouping embeddings by voice (AHC, spectral, VBx) |
| EEND | End-to-end neural diarization (one network, per-frame speaker probabilities) |
| Sortformer | NVIDIA EEND variant that orders speakers by arrival time |
| Speaker cache / FIFO | Streaming memory that keeps speaker identities stable |
| Gate | Pass audio only when the user speaks |
| Separation | Split a mixture into one track per speaker |
| PIT | Permutation-invariant training (solves "which output is which speaker") |
| TSE | Target speaker extraction (separation conditioned on an enrollment) |
| Mask | Per time-frequency weight that keeps or removes energy |
| Causal | Uses only past (+ tiny lookahead) audio; can stream |
| TS-ASR | ASR that transcribes only the target speaker |
| WER | Word error rate |
| SI-SDR(i) | Separation quality in dB (improvement over the mixture) |
| EER / minDCF | Speaker verification error measures |
| RTF / RTFx | Speed relative to real time |
| Algorithmic latency | Delay built into the design (chunk + lookahead) |

---

## 10. Where to go next in this repo

- `README.md`: overview table, all results, blockers.
- `models/<name>/README.md`: how each model was set up, its numbers, and its quirks.
- `demo/README.md`: the live demo (pick a model, talk, watch the diarization and transcript).
- Good first reads per topic: Nemotron 3 (`models/nemotron3-diarization`), REAL-TSE (`models/real-tse-causal`), VoxLock (`models/voxlock`), TitaNet (`models/titanet-large`), pyannote 3.1 (`models/pyannote-diarization-3.1`).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
