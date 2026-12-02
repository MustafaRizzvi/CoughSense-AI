# Local Ollama experiments

## What was installed and tested

The installed model was `qwen3.5:4b-q4_K_M` (3.3 GB download). The local Ollama server reported version 0.40.19 during testing. Its model entry advertised completion, vision, tools and thinking. This Qwen checkpoint works with text and images. The trial app turns a waveform into supported inputs so Qwen can make the final decision. It does not import the Final detector or use its AST, CED, YAMNet or HeAR models.

The trial sends structured JSON requests to `http://127.0.0.1:11434/api/chat`, using a 4,096-token context, thinking disabled, temperature 0 and a 96-token output cap. Qwen chooses a closest class and returns a qualitative clear/ambiguous evidence label. The app maps ambiguity to Uncertain. The three modes apply shared deterministic checks for length, silence and clipping before calling Ollama. The trial only tests cough presence.

| Trial | Input to Qwen |
|---|---|
| Spectrogram image | A plotted log-mel representation of the whole recording. |
| Numerical sound features | A compact set of timing, energy and frequency measurements from a two-second region. |
| Labeled feature neighbors | The measured features plus closest references from a numerical index built from 600 VocalSound clips across 100 speakers. The index includes MFCC statistics, normalizes feature distances, and retrieves up to seven different speakers. |

The first two test representations directly. The third does retrieval over labeled public examples. None fine-tunes Qwen's weights. The index excludes the user's recordings. The zip contains no raw reference WAVs.

## Actual test on the laptop

There were 33 recordings and 99 decisions across three methods. The 24 VocalSound holdout clips comprised one cough and one throat clear from each of 12 speakers outside the reference index. The other inputs were four saved coughs, three everyday non-cough controls, silence and clipping. These are small exploratory tests.

| Method | Held-out coughs accepted | Held-out throat clears falsely accepted | Saved coughs accepted | Median held-out wall time |
|---|---:|---:|---:|---:|
| Spectrogram image | 10/12 | 9/12 | 3/4 | 0.94 s |
| Numerical sound features | 1/12 | 1/12 | 0/4 | 0.68 s |
| Labeled feature neighbors | 5/12 | 3/12 | 2/4 | 0.67 s |

The image method accepted the most coughs and also falsely accepted most throat clears in this sample. The neighbors method is a candidate for further experiments, with substantial misses and uncertainty. The existing CoughSense detector remains the baseline. Initial setup included one visual request timeout before the completed trials. The Chrome trial page showed “No microphone found” in the laptop session, so the comparison used saved clips and public inputs. The complete decision CSV and JSON summary are in `evidence/`.

## Where embeddings and model tuning fit

- **Audio embeddings already used by Final.** HeAR extracts acoustic features for the two installed classifier heads. Caching frozen training embeddings speeds offline iteration. Fresh audio still needs inference, and any reuse at runtime must use the same waveform region and preprocessing.
- **The trial's feature vectors.** These are deterministic acoustic measurements for the nearest-neighbor reference index. They are distinct from HeAR embeddings and Ollama text embeddings.
- **Ollama text embeddings.** Useful for retrieving approved written references if a future text explanation feature warrants it. These are text retrieval vectors.
- **Qwen adaptation.** A later experiment could use reviewed text examples of cough observations and desired follow-up responses. Training would happen in a separate framework, followed by an import/export compatibility check for serving in Ollama. No fine-tune was run in this project. No raw audio or HeAR vectors were fed into Qwen for fine-tuning.

If improving live accuracy is the goal, benchmark the complete detector on fresh microphone recordings and held-out speakers/devices. Compare missed coughs, false acceptances, uncertainty and runtime. Use the four saved coughs as regression checks and keep the older Final baseline available.

[Installed model listing](https://ollama.com/library/qwen3.5:4b-q4_K_M) · [Ollama chat API](https://docs.ollama.com/api/chat) · [Structured outputs](https://docs.ollama.com/capabilities/structured-outputs) · [Ollama text embeddings](https://docs.ollama.com/capabilities/embeddings) · [Importing models](https://docs.ollama.com/import) · [VocalSound](https://github.com/YuanGongND/vocalsound)
