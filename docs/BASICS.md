# Speech basics for a customer care voice agent

This guide is for engineers new to speech processing who build or run a **customer care voice agent**: a bot that answers phone calls, listens to the caller, and replies with a synthetic voice. It explains, from the bot's point of view, why the bot sometimes "hears" people who are not the caller, and what the building blocks in this repo (VAD, speaker embedding, diarization, gate, target speaker extraction, TS-ASR) do about it. It also covers how the models work inside, how we measure them, and how to choose one.

You need: basic signals (sampling), basic ML (encoder, loss, softmax), basic linear algebra (vectors, cosine). Nothing else.

---

## 1. The voice agent and the "second voice" problem

A typical customer care voice agent:

```
 caller's phone ──► telephony (SIP / WebRTC, often 8 kHz) ──► voice agent server
                                                                 │
   ┌─────────────────────────────────────────────────────────────┘
   ▼
 audio in ─► [ VAD / turn detection ] ─► STT (Whisper) ─► LLM (intent, answer) ─► TTS ─► audio out ─► caller
                 "is the caller done?"     "what did they say?"   "what do we reply?"   "say it"
```

The bot works well in a quiet room. Real callers are rarely in one:

| Situation at the caller's side | What the bot hears | What goes wrong |
|---|---|---|
| Family member talking nearby ("ask them about the refund!") | Two voices | STT writes both; the LLM answers a question the caller never asked |
| TV / radio in the background | Speech that isn't a person in the room | Random words in the transcript; the bot thinks the caller is still talking |
| Call from an open office or a shop | Colleagues, customers | The bot never sees "end of turn" and doesn't reply |
| Speakerphone with two people (e.g. a husband and wife on one account) | Two real participants | You may *want* both, but need to know who said what |
| Caller in a car / street | Noise, other voices | Wrong words, false barge-in |
| The bot's own TTS voice leaking back (echo) | The bot's own words | The bot interrupts itself or transcribes its own speech |

The fix is a box in front of STT that **keeps the caller and drops other voices**:

```
 audio in ─► [ keep only the caller ] ─► VAD / turn detection ─► STT ─► LLM ─► TTS
```

What a second voice costs, measured in this repo (Whisper large-v3-turbo on our test set):
- Clean single-speaker audio: **2.2%** word error rate (WER).
- Mixtures with 1–2 other voices: **31.3%** WER; real Krisp calls (work, call center, phone): **26.5%**, with **42 background words per minute** leaking into the transcript.
- With the best boxes in front: **5–10%** WER and under 1 leaked word per minute.

---

## 2. Audio basics for phone calls

| Term | Meaning | Voice agent note |
|---|---|---|
| **Sample rate** | Samples per second. 16 kHz = 16,000 numbers per second. | Phone lines (PSTN, Twilio media streams) are usually **8 kHz** and only carry up to 4 kHz. WebRTC / app calls are 16–48 kHz. Most models here expect 16 kHz; upsampling 8 kHz phone audio to 16 kHz works but doesn't add back the missing band. Not tested on real 8 kHz calls in this repo. |
| **Codec** | How audio is compressed on the line (G.711, Opus, …). | Lossy codecs and packet loss blur voices; test with real call audio. |
| **Frame** | A short slice of audio, 10–40 ms, the unit a model looks at. | Telephony sends audio in 20 ms packets, so 20–40 ms models fit naturally. |
| **Spectrogram / mel features** | Audio as frequency over time; mel = ~80 bands spaced like human hearing. | The standard input for STT, VAD and speaker models. |
| **Mask** | A 0–1 weight per time-frequency cell: how much to keep. | How most voice-isolation models produce clean audio. |
| **dBFS** | Loudness relative to full scale; speech about −20 to −30, silence below −50. | The demo's pause trigger uses −45 dBFS as "quiet". |
| **AEC** (acoustic echo cancellation) | Removes the bot's own TTS voice from the incoming audio. | Needed for **barge-in** (the caller interrupting the bot). Usually done by the phone or the media server, not by the models here. |

```
caller audio (8/16 kHz) ─► frames (20 ms) ─► FFT ─► spectrogram ─► mel bands ─► model
```

---

## 3. The building blocks, from the bot's point of view

### 3.1 VAD and turn detection: "is the caller speaking? are they done?"
A **VAD** (voice activity detector) gives a speech probability per frame (0…1); a threshold turns it into speech / silence. The voice agent uses it for:
- **End of turn:** after the caller stops for ~0.5–1 s, send the turn to STT/LLM.
- **Barge-in:** the caller starts speaking while the bot talks, so stop the TTS.

A VAD **doesn't know who is speaking**. A TV or a colleague also counts as speech, so the bot never sees end-of-turn, or barges in on itself. VADs are tiny (TEN-VAD 75K params, Silero 0.25M) and run on CPU in under 1 ms per frame.

Rows: Silero VAD, TEN-VAD, FireRedVAD, pyannote segmentation-3.0.

### 3.2 Speaker embedding (voiceprint): "does this sound like the caller?"
A network turns 1–10 s of speech into a fixed vector of 192–512 numbers, the **embedding** (also called a voiceprint, x-vector or d-vector). The same person gives nearby vectors.

```
segment ─► fbank ─► CNN/TDNN encoder ─► pooling over time ─► 192-d vector e
caller enrollment ────────────────────────────────────────► e_ref
similarity = cosine(e, e_ref)      1.0 = same voice direction, ~0 = unrelated
```

- **Training:** classify thousands of speakers (VoxCeleb) with a margin loss (AAM-softmax). Afterwards drop the classifier and keep the vector before it.
- **Verification:** "is this the caller?" = cosine above a threshold. **EER** = error rate at the threshold where false accepts equal false rejects (lower is better).
- **In customer care** the same tech also does **voice biometrics**, i.e. "verify the caller is the account owner". That is a different (and regulated) use; here we only need "same person as earlier in this call".
- Weak spots: very short segments (<1 s), two voices in one segment, different mic/line than the enrollment.

Rows: TitaNet-L (best hard-set EER here: 2.3%), CAM++, ERes2Net, WeSpeaker ResNet34 / SimAM, ECAPA-TDNN, ReDimNet2, ECAPA2.

### 3.3 Where does the caller's enrollment come from?
Target-speaker methods need a few seconds of the **caller's** voice. A customer care bot usually has no voice profile in advance, so:

| Option | How | Trade-off |
|---|---|---|
| **Self-enrollment from the call** | Use the caller's first answer after the greeting ("Hi, I'm calling about my bill…"), 3–6 s. | Easy, no setup. Fails if someone else speaks first or talks over that answer. |
| **Rolling enrollment** | Keep updating the voiceprint from confident caller segments. | Robust to voice/mic changes; risk of slowly drifting to the wrong voice. |
| **Stored profile** | A voiceprint from earlier calls or an app, like Teams voice profiles (§8). | Best quality; needs consent and storage of biometric data. |
| **No enrollment** | "Dominant / nearest voice" isolation, or diarize everyone and pick the main speaker. | Works from the first word, but may pick the wrong person when the background voice is louder. |

Privacy note: a stored voiceprint is biometric data in many jurisdictions (e.g. a special category under GDPR, and the Illinois BIPA law in the US). An in-call enrollment that's thrown away after the call is much easier to justify than a stored profile. Check with your legal team.

### 3.4 Verification gate (VAD + embedding): the simplest fix
```
audio ─► VAD ─► speech blocks (~1 s) ─► embed ─► cosine vs caller ≥ τ ? ─► pass to STT / drop
```
- Cheap, easy to explain, runs on CPU.
- Fails on **overlap**: when the caller and a background voice talk at the same time, one block gets one score.
- Adds about 1 s of delay (it needs a block to score).

Row: "VAD + speaker-verification gate (DIY)". In the demo, any embedding model shows this as a live "similarity to enrollment" curve.

### 3.5 Speaker diarization: "who spoke when"
Diarization splits audio into anonymous speakers: spk0 from 0–3 s, spk1 from 2.5–6 s. For a voice agent it answers "which parts are the caller?" and, on speakerphone calls, "who asked what?".

**Classic (clustering) pipeline:**
```
audio ─► segmentation (who is active per frame, short windows)
      ─► embedding per local speaker ─► clustering (AHC / spectral / VBx) ─► timeline
```
Needs the whole recording or a long buffer, so it's **offline**: good for post-call analytics, QA and call summaries, too slow for live turns. Examples: pyannote 3.1 / community-1, NeMo cascaded (TitaNet + MSDD), DiariZen, 3D-Speaker, sherpa-onnx, Senko.

**End-to-end streaming diarization (EEND / Sortformer):** one network outputs, per frame, a probability for each speaker slot, including overlap. **Sortformer** (NVIDIA; Nemotron 3 Diarization, Streaming Sortformer v2.1) orders slots by **arrival time**: the first voice heard goes to slot 0. A **speaker cache** keeps identities stable over a long call.

**The trick that makes it a caller gate: enrollment prefeed.** Play the caller's enrollment into the diarizer first, then the live call. The caller arrives first, so the caller is slot 0, and slot 0's activity is the gate:
```
[ caller's first answer 4 s ][ 0.3 s silence ][ live call ... ] ─► Sortformer ─► slot 0 = caller ─► gate ─► STT
```
Measured here: with Nemotron 3 the caller stayed on slot 0 in 34/34 test files, and WER dropped to 5.6% on real Krisp calls.

**Speakerphone with two real participants:** use "diarize all speakers" (no enrollment) and tag each transcript word with a speaker, like Soniox does (§8). The demo shows this live.

### 3.6 Gate vs extraction: two ways to keep the caller
| | **Gate** | **Extraction** |
|---|---|---|
| Idea | Pass the original audio only *while the caller talks*. | Rebuild the caller's voice *at every moment*, even under another voice. |
| Background voice while the caller is silent | Removed | Removed |
| Background voice **while the caller talks** (overlap) | Passes through | Removed (if the model is good) |
| Risk | Clips the first/last word of a turn. | Distorts the voice or deletes words; generative models can invent words. |
| Latency | Streaming diarizer: 0.3–1 s | Causal extractor: 30–70 ms |
| Examples here | Nemotron 3, Sortformer, VAD + verification, pyannote | VoxLock, REAL-TSE, WeSep, USEF |

For a customer care bot most background speech happens *between* the caller's sentences (a family member reacting, a TV), so a good gate already removes most of it. Extraction wins when people talk over the caller.

### 3.7 Target speaker extraction (TSE): "the caller's voice only"
Separation conditioned on the caller's enrollment:
```
call audio ─► encoder ──────────────────┐
                                         ├─► fuse ─► separator blocks ─► mask ─► decoder ─► caller-only audio ─► STT
caller enrollment ─► speaker encoder ─► cue ┘
```
- **Speaker cue:** an embedding (SpeakerBeam, WeSep), a time-frequency map of the enrollment (REAL-TSE *tfmap*), or attention between the enrollment and the call (USEF).
- **Separator:** Conv-TasNet / SpEx+ (time-domain convolutions), BSRNN (band-split RNN), TF-GridNet (time-frequency attention).
- **Causal** (only past audio plus a tiny lookahead) means it can stream at 20–40 ms per chunk, which suits a live bot. Non-causal models are often better but need the whole utterance.
- **Training data decides everything.** Models trained only on clean read speech (WSJ0-2mix) collapsed on our real calls (ClearerVoice SpEx+: Krisp WER 88%). Models trained on varied, real-like data held up (REAL-TSE tfmap: 7.7%; VoxLock: 9.6%).
- **Generative TSE** (SoloSpeech, SAM-Audio, AuK) synthesizes new audio. It can **invent words**, which is dangerous in customer care (account numbers, amounts), and it is slow.

Rows: VoxLock, REAL-TSE causal, WeSep, USEF-TSE, TD-SpeakerBeam, ClearerVoice, SoloSpeech, SAM-Audio.

### 3.8 Noise suppression vs voice isolation
- **Noise suppression** removes non-speech noise (traffic, fans, keyboards). Example: DeepFilterNet3. It does **not** remove other voices.
- **Voice isolation without enrollment** keeps the dominant near-field voice and also suppresses background voices. Example: Hush (Krisp leakage 1.5 words/min, but it hurt our overlap set). It's useful from the first word, before an enrollment exists.

### 3.9 Target-speaker ASR (TS-ASR)
Instead of cleaning audio, the STT model itself takes the call plus a hint about the caller and writes only the caller's words.
- **DiCoW / SE-DiCoW:** Whisper conditioned on per-frame "silence / caller / other / overlap" masks from a diarizer.
- **Multitalker Parakeet:** one ASR instance per speaker, driven by Sortformer, giving speaker-tagged streaming text.
- **WhisperX:** transcribe, diarize, then assign each word to a speaker.

These **replace** your STT. Choose them only if you're free to change it; otherwise put a gate or extractor in front of the STT you have.

### 3.10 Hard vs soft target speaker
Analogy: hard mode is a bouncer with a photo of the guest. Soft mode is a host who has no photo, sorts everyone into tables, and then has to guess which table is the guest.

- **Hard (with enrollment):** you give the model a few seconds of the caller first. It keeps that voice only. All the tables in section 7 and the main README results are hard mode.
- **Soft (no enrollment):** the model finds the speakers on its own and gives **one stream per speaker**. You still have to decide which stream is the caller.

```
hard:  call + caller clip ─► model ─► caller only
soft:  call ─► model ─► spk0, spk1, (spk2 ...) ─► pick the caller ─► STT
                 │
                 ├─ separator: always N fixed streams (MossFormer2, TIGER: 2)
                 └─ diarize + extract: diarizer finds speakers live; each speaker's solo speech
                    becomes their voiceprint; REAL-TSE extracts each one (demo "Diarize + extract")
```

What we measured (README "Soft mode"):
- **Diarize + extract (Nemotron 3 + REAL-TSE)** reached 8.2% WER on the real calls with no enrollment (hard REAL-TSE: 7.7%). It needs each speaker to talk alone for about 3 s. When people always overlap, no voiceprint forms.
- **MossFormer2** separates best (11.6 dB all-speaker SI-SDRi), but always gives exactly 2 streams.
- **Picking the caller is the hard part.** "The stream with the most speech" is right on the real calls for some models and badly wrong for others (WER over 100%). In a voice agent, use stronger hints: the caller usually speaks first after the greeting, answers the bot's questions, and is the loudest near-field voice. Once you know which stream is the caller, save its voiceprint and switch to hard mode for the rest of the call.

---

## 4. Latency: the voice agent's budget

A caller expects a reply within about a second of finishing a sentence. Every box adds to that:

```
caller stops ─► end-of-turn wait (VAD) ─► STT final ─► LLM first token ─► TTS first audio ─► caller hears reply
                ~0.5–0.8 s                 ~0.1–0.3 s    ~0.2–0.5 s           ~0.1–0.2 s
                (typical ranges, depend on your stack; not measured here)
```

The "keep the caller" box adds its **algorithmic latency** to the STT input:

| Term | Meaning | Examples |
|---|---|---|
| **Chunk** | New audio processed per step | VoxLock 40 ms; Nemotron "low" 720 ms |
| **Lookahead** | Future audio waited for | Nemotron low 320 ms |
| **Algorithmic latency** | Chunk + lookahead (fixed by design) | VoxLock 64 ms; REAL-TSE 32 ms; Nemotron low 1.04 s, ultra_low 0.32 s |
| **Compute per chunk** | Processing time per chunk on your machine; **real time** = less than the chunk length | Nemotron low: ~150 ms per 720 ms on our (throttled) T4 |
| **RTF / RTFx** | Processing time ÷ audio time / its inverse | RTF 0.05 = 20× faster than real time |
| **Offline** | Needs the whole recording | Clustering diarizers: post-call analytics only, or run on each pause |

Practical reading:
- **Under ~100 ms** (VoxLock, REAL-TSE): invisible to the caller and safe for barge-in.
- **0.3–1 s** (streaming diarizers): fine if it overlaps with the end-of-turn wait, which the bot spends waiting anyway. Tune the end-of-turn timer together with it.
- **Offline**: use for call summaries, QA scoring and agent coaching, not live turns.

---

## 5. How we measure (what the numbers mean for a bot)

| Metric | Meaning | Why the bot cares |
|---|---|---|
| **WER** | Wrong, missing and extra words ÷ reference words, after the same Whisper reads the audio. Also reported per file (median). | Directly drives intent and slot errors (wrong order number, wrong product). |
| **Leaked words / min** | Words written while **only the background person** talks (Krisp calls). | The "answering the TV" problem: lower is better, close to 0 is the goal. |
| **SI-SDR / SI-SDRi** | Separation quality in dB vs the clean caller (improvement over the raw call). | Higher means cleaner audio; negative means the model made it worse. |
| **Frame F1** | Precision / recall of "caller active" frames. | Low recall = clipped words; low precision = background passes. |
| **EER / minDCF** | Voiceprint error rates. | Quality of the "is this the caller?" decision. |
| **Channel-0 drift** | How often the caller did *not* land on slot 0 (prefeed). | Drift means the bot follows the wrong person. |

Test data: 24 synthetic LibriSpeech mixtures (controlled overlap) and 10 real **Krisp** calls (work, call center, phone scenarios). For a voice agent, **Krisp numbers matter most**; the synthetic set shows overlap behavior.

---

## 6. Failure modes to expect in production

- **Domain mismatch:** clean-speech, 8 kHz-WSJ, Mandarin- or Korean-trained models broke on our calls. Test on your own call recordings, in your callers' languages and accents.
- **Bad self-enrollment:** someone else answered the greeting, or 2 s of noisy speech. Use a confidence check, or fall back to "no enrollment" mode.
- **Overlap:** gates pass the background voice during the caller's speech; extractors may drop the caller's words.
- **Similar voices** (family members): the pick between two speakers can be close; prefer models with good EER and longer enrollments.
- **Identity drift on long calls:** two 8-speaker Sortformer fine-tunes moved the caller to another slot mid-call. Check the caller's slot during the call, not only at the start.
- **Hallucination:** Whisper writes text on silence or noise; generative extractors make it worse. Risky for numbers and names.
- **Echo of the bot's own voice:** without AEC, the bot's TTS becomes a "background speaker".
- **Speed on the real hardware:** our T4 throttles itself when hot. Time on your deployment machines, with your number of concurrent calls.

---

## 7. How to choose for a customer care voice agent

### Step 1: answer six questions
```
1. Do you get the caller's voice before you need it?
     yes (first answer / stored profile) ─► target-speaker gate or extractor
     no                                  ─► voice isolation without enrollment first, then switch on enrollment
2. Live turns or post-call?   live ─► streaming gate or causal extractor;   post-call ─► offline diarizer / TS-ASR
3. Latency you can add?       < 100 ms ─► causal extractor (VoxLock, REAL-TSE)
                              0.3–1 s  ─► streaming diarizer gate (Nemotron 3)
4. Hardware per call?         CPU ─► VoxLock int8, sherpa-onnx, VAD + verification;   GPU ─► everything else
5. Can you change the STT?    no ─► gate / extractor in front;   yes ─► TS-ASR is an option
6. License for a commercial product?  avoid CC BY-NC weights (DiariZen, USEF, ECAPA2, SoloSpeech)
```

### Step 2: shortlist from this benchmark
| Voice agent need | First pick | Result here | Watch out |
|---|---|---|---|
| Live gate in front of Whisper (GPU) | **Nemotron 3 Diarization** + prefeed of the caller's first answer | Krisp WER 5.6%, synthetic 10.7%, caller on slot 0 in 34/34 | 1.04 s latency (0.32 s mode); GPU per stream |
| Lowest added latency, caller-only audio | **REAL-TSE tfmap_context_causal_100** | Krisp 7.7%, 32 ms, Apache-2.0 | Needs a streaming loop for production |
| CPU-only deployment | **VoxLock int8** | Krisp 9.6%, 64 ms; ships Pipecat / LiveKit plugins and an 8 kHz path (per its card) | ~4 CPU threads per call on our old Xeon |
| Speakerphone with 2+ participants | **Nemotron 3** in "diarize all" mode + transcript word tagging | Same model, no enrollment | Speaker labels are anonymous (spk0, spk1) |
| Post-call transcripts and QA | **DiariZen-Large** or **NeMo cascaded** gate | Krisp 5.7% / 6.1% | DiariZen is non-commercial; both offline |
| DIY gate with a voiceprint | **TitaNet-L** + a VAD | Best hard EER (2.3%) | Can't separate overlap |
| No enrollment yet (start of call) | **Hush** voice isolation | 1.5 leaked words/min on Krisp | Hurt overlap audio in our tests |

A common pattern that combines them:
```
call start ─► no-enrollment isolation (first 1–2 turns)
           ─► caller's first answer becomes the enrollment
           ─► target-speaker gate / extractor for the rest of the call
post-call  ─► offline diarization + full transcript for QA and summaries
```

### Step 3: prove it on your calls
1. Collect 20–50 real calls (with consent), each with a few seconds of the caller alone and a reference transcript.
2. Try the top 3 in the demo (`demo/README.md`): record an enrollment, talk with a colleague, and watch the live transcript.
3. Run this benchmark on your calls and compare WER, leaked words and latency against no box at all.

---

## 8. How companies use these ideas

Public examples of the same building blocks (from vendor docs and papers; internal details are not public and not verified here):

| Company / product | What it does | Building block | Relevance to a customer care bot | Source |
|---|---|---|---|---|
| **Krisp: background voice cancellation / Voice Isolation** | Removes other people's voices around the speaker on calls; its Voice Isolation API sits in front of speech-to-text for voice agents. | Voice isolation (target / dominant voice) | Exactly our problem; Krisp also published the call benchmark used here | [Krisp (archived product page)](https://webcf.waybackmachine.org/web/20230323214851/https://krisp.ai), [third-party review](https://apidog.com/blog/krisp-voice-isolation-review-fixing-the-second-voice-problem-in-voice-ai-agents/) |
| **Microsoft Teams: voice isolation** | Keeps the user's voice, removes other voices and noise, using a ~30 s voice profile stored on the device. | Personalized speech enhancement = TSE with enrollment | Shows the stored-profile option and its privacy design | [Microsoft Learn](https://learn.microsoft.com/en-us/microsoftteams/voice-isolation), [Teams blog](https://techcommunity.microsoft.com/blog/microsoftteamssupport/teams-meetings-voice-isolation-help-your-voice-stand-out/4524496) |
| **Google: VoiceFilter-Lite** | On-device model keeping only the enrolled user's speech before streaming speech recognition; 2.2 MB, 25% WER gain on overlapping speech (paper). | Speaker-conditioned separation on STT features | Proves the "filter in front of STT" design at small size | [Google Research blog](https://research.google/blog/improving-on-device-speech-recognition-with-voicefilter-lite/), [arXiv 2009.04323](https://arxiv.org/pdf/2009.04323) |
| **Amazon Alexa: Voice ID / voice profiles** | Recognises household members after reading ~10 phrases; personalises answers and limits purchases. | Speaker verification with embeddings | The voice biometrics side: "who is this caller?" | [Alexa developer blog](https://developer.amazon.com/en-US/blogs/alexa/alexa-skills-kit/2019/10/recognize-voices-and-personalize-your-skills), [TechRadar](https://techradar.com/news/amazons-alexa-can-now-recognize-individual-voices-and-users) |
| **Soniox: speech-to-text with diarization** | Real-time transcription where every token carries a speaker label; its docs note real-time labels can flip briefly before settling. | Streaming STT + streaming diarization | The speakerphone case; the demo's transcript copies this style | [Soniox docs](https://soniox.com/docs/stt/concepts/speaker-diarization) |
| **pyannoteAI** | Hosted diarization API (Precision-2) from the authors of the open pyannote models benchmarked here. | Clustering diarization | Post-call transcripts, QA, analytics | [pyannoteAI models](https://www.pyannote.ai/md/models) |
| **NVIDIA: NeMo** | Open-source toolkit with Sortformer, TitaNet and MSDD, behind several rows here. | Diarization, embeddings, TS-ASR | Self-hosted streaming diarization for live calls | [Nemotron 3 Diarization card](https://huggingface.co/nvidia/Nemotron-3-Diarization) |

The pattern: tools for **one known user** (Teams, VoiceFilter-Lite, Alexa) use an **enrollment** and embeddings. Tools that must handle **anyone** (Soniox, pyannoteAI) use **diarization**. Tools built **for calls and voice agents** (Krisp, VoxLock) put **voice isolation in front of STT**, which is the position this benchmark tests.

---

## 9. Glossary

| Word | Short meaning (voice agent view) |
|---|---|
| Voice agent / voicebot | Bot that talks on calls: STT → LLM → TTS |
| STT / ASR | Speech-to-text (Whisper here) |
| TTS | Text-to-speech: the bot's voice |
| Turn / end-of-turn | One caller utterance; detecting that the caller has finished |
| Barge-in | Caller interrupts the bot while it speaks |
| AEC | Acoustic echo cancellation: removes the bot's own voice from the input |
| Caller / target speaker | The person the bot must listen to |
| Interferer / background voice | Anyone else the mic hears |
| Hard / soft target speaker | With an enrollment of the caller / without one (find all speakers, then pick) |
| Blind pick | Choosing the caller's stream with no enrollment (e.g. the stream with the most speech) |
| Enrollment | A few seconds of the caller's voice (first answer or stored profile) |
| VAD | Is anyone speaking? (per frame; doesn't know who) |
| Embedding / voiceprint | A vector describing a voice |
| Cosine similarity | How close two voiceprints are |
| Verification | Is this the caller? |
| Diarization | Who spoke when (anonymous speakers) |
| Clustering | Grouping voiceprints by speaker (offline) |
| EEND / Sortformer | One network that outputs per-frame speaker activity; Sortformer orders speakers by arrival |
| Enrollment prefeed | Play the caller's voice first so the caller becomes slot 0 |
| Gate | Pass audio only while the caller speaks |
| TSE / voice isolation | Keep only the caller's voice, even during overlap |
| Causal | Uses only past audio (+ tiny lookahead): can stream |
| TS-ASR | STT that transcribes only the caller |
| WER | Word error rate |
| Leaked words / min | Background words that reach the transcript |
| SI-SDR(i) | Separation quality in dB (improvement) |
| RTF / RTFx | Speed vs real time |
| Algorithmic latency | Delay built into the design (chunk + lookahead) |

---

## 10. Where to go next in this repo

- `README.md`: overview table, all results, blockers.
- `demo/README.md`: the live demo. Pick a model, record an enrollment, talk with a colleague, and watch the diarization and live transcript.
- Model folders worth reading first: `models/nemotron3-diarization` (live gate), `models/real-tse-causal` (low-latency extractor), `models/voxlock` (CPU extractor for voice agents), `models/titanet-large` (voiceprints), `models/pyannote-diarization-3.1` (classic diarization).

## Prepared By
Kawshik Kumar Paul  
Senior Software Engineer | Researcher  
Department of Computer Science and Engineering (CSE)  
Bangladesh University of Engineering and Technology (BUET)  
Email: kawshikbuet17@gmail.com  
