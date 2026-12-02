# CoughSense AI — project guide

## Purpose and limits

CoughSense AI is a Windows Python and Gradio application for acoustic analysis of a short cough recording. It asks whether the clip is usable, whether there is sufficient evidence of a cough, and, if one is detected, whether it sounds wet or dry. The project aims to catch soft and clear microphone coughs while avoiding false acceptance of speech, throat clearing, background noise, silence and distortion. Wet/dry wording describes how the sound resembles labeled examples. The app cannot establish mucus, cause, severity, infectious status or a diagnosis. No disease screening, including TB screening, is active. Historical medical research material is outside the Final app.

## Final user experience

The Analyze tab accepts a 3–5 second microphone recording or upload. The built-in Gradio control handles waveform, playback and trim. After a recording is ready the user can choose Try again or Analyze recording. During analysis the browser shows elapsed time. The Final release removed the static progress bar. Results start with the Cough Summary. Buttons open or hide the Audio Quality Report and Log-Mel Spectrogram. The About tab explains the project and has a horizontal, left-to-right flowchart with scrolling on narrow screens.

| State | Meaning in the app |
|---|---|
| Accepted | Sufficient evidence of a cough. The wet/dry assessment runs separately and can be tentative, unclear, or unavailable. |
| Uncertain | The app could not confirm cough presence. There is no wet/dry assessment. |
| Rejected | The clip failed a quality check or lacked convincing cough evidence. The report gives the reason. |

**Discuss with Gemini** is available after Accepted or Uncertain. Starting the chat sends the acoustic observation and any selected duration, symptoms or possible exposures as text context to Gemini. The recording stays in CoughSense, and the selections are not detector inputs. The server uses `GEMINI_API_KEY`, defaults to Gemini 3.5 Flash-Lite and retries transient server errors once. Rejected recordings hide chat, and switching recordings clears the local conversation.

For Accepted recordings, **Download report** appears under the Recording guide. It saves the summary, technical report and spectrogram as a one-page PDF.

## Runtime flow

`Microphone or upload → playback/trim → quality checks → sliding-window AST → optional corroboration → cough result → optional wet/dry description → summary and technical outputs`

1. **Quality checks and preparation.** Decode the input, enforce 3–5 seconds, reject empty/invalid inputs, check clipping on each native channel, convert to mono, resample to 16 kHz, and reject near-silence using both whole-recording and short-frame energy. Checks happen before model inference. Length, RMS amplitude, clipping ratio, contrast and spectral flux support the technical report. The log-mel chart shows time, frequency and relative energy.
2. **AST first pass.** Pretrained MIT Audio Spectrogram Transformer runs on 1.5-second windows with a 0.5-second hop and on the whole clip. It scores cough, throat clearing and speech. A direct acceptance needs a strong cough score of at least 0.50, margins over throat clearing and speech, and a neighboring window with supporting cough evidence of at least 0.20. Whole-clip scores provide context. Lower or conflicting evidence can yield Uncertain.
3. **Corroboration for ambiguous clips.** CED-Tiny uses focused and context windows. YAMNet checks for overlapping evidence from the same event. The CoughSense V2 event classifier can provide additional support using a frozen Google HeAR embedding. The Final detector also searches for a separate cough-like event when the strongest event is ambiguous with throat clearing, requiring support from CED, YAMNet and the learned event classifier for that separate sound. This avoids treating throat clearing itself as confirmed cough.
4. **Wet/dry classification.** Accepted recordings are evaluated by a separate logistic head on a 512-value HeAR embedding of a two-second acoustic region. Strong wet/dry cutoffs are 0.65 and 0.35. Intermediate scores can be tentative or unclear. Audio scores are project decision scores, not clinical probabilities.
5. **Outputs.** Python builds the structured result and summary. The technical report can show rejection reasons, raw acoustic scores and corroborating time ranges. Gradio and browser JavaScript handle the guided UI and timer. Python handles Gemini requests and PDF generation. The Python acoustic models run on the host, with cached pretrained checkpoints and local ONNX files.

## Source map

| File in `final_app/` | Role |
|---|---|
| `app.py` | Gradio interface, analysis orchestration, reports, timers, Gemini chat, and accepted-only PDF export. |
| `audio_analysis.py` | Quality checks, normalized audio, analysis stages and spectrogram. |
| `cough_detector.py` | Loads AST and implements score windows and initial decision rules. |
| `ced_detector.py` | CED-Tiny/YAMNet ONNX inference and same-event corroboration. |
| `cough_event_model.py` | V2 cough-presence head using frozen HeAR features. |
| `cough_type_model.py` | HeAR encoder and wet/dry head. |
| `cough_summary.py` | Plain-language wording for the summary. |
| `models/` | CED-Tiny and YAMNet ONNX files plus V2 and wet/dry classifier weights. |
| `requirements.txt`, `manifest.json`, `README.md` | Dependencies, file digests and official snapshot setup notes. |

Python 3.11, Gradio, librosa, NumPy, Matplotlib, PyTorch, Transformers and ONNX Runtime are the main runtime tools. scikit-learn is used in model training. AST and the HeAR encoder can use CUDA. The ONNX review code uses CPU execution.

## Data and training

- **V2 cough-event head.** A standardized logistic-regression head trained on frozen HeAR vectors. Training used vocal events from 270 VocalSound speakers and 120 separate COUGHVID cough clips. VocalSound includes coughs, throat clears, sneezes, laughter, sighs and sniffs. The split used 40 calibration speakers and 75 held-out speakers distinct from those seen in training. COUGHVID was partitioned by recording ID. The configured event threshold is 0.56.
- **Wet/dry head.** A standardized logistic model on frozen HeAR vectors trained with 246 balanced COUGHVID recordings, including 123 per class. Labels were clinician listening annotations. Conflicting type labels and clips with a cough score below 0.75 were excluded. Train/validation/held-out counts were 147/49/50. Public recording IDs do not establish unique patients.
- **Personal recordings.** They were used for app regression checks. They did not train either head or establish thresholds. Earlier tutorials about acoustic or symptom-based medical screening do not describe deployed functionality.

## Evaluation and caveats

| Check | Observed result |
|---|---|
| V2 standalone head, held-out VocalSound | 71/75 coughs accepted. 7/113 other vocal clips falsely accepted. |
| V2 standalone head, simulated speaker/room replay | 66/75 coughs accepted. 5/113 other vocal clips falsely accepted. |
| V2 standalone head, held-out COUGHVID clips | 29/30 coughs detected. |
| Wet/dry head, forced binary decision | 58% balanced accuracy over 50 held-out recording IDs. |
| Wet/dry head, stronger cutoffs | Strong type label on 5/50, with 4 of those 5 matching the recorded label. |
| Full-app evaluation during the guided-flow update | On the 45-cough / 45-throat-clearing check, the final event-logic update and the previous version both detected 28 coughs and both falsely accepted two throat clears. The final event logic additionally recovered the saved original soft cough. This is a limited evaluation with curated clips. |
| Full-app local controls | Saved soft, forceful, microphone and replayed cough examples were accepted after the detector update. AC, silence, clipping and synthesized speech were rejected in the regression check. Eight additional throat-clearing controls were rejected or uncertain. |

The standalone head numbers cannot stand in for the full app's performance. For wet/dry, show coverage alongside agreement, and avoid claiming 80% overall. Cough controls and curated test clips do not establish clinical validation or broad microphone reliability.

The offline experiment with **550 extra public source coughs** was never installed. Its main comparison changed cough detections from 71/75 to 70/75 and false acceptances from 7/113 to 11/113. A smaller holdout favored the candidate on both counts. The compared app outputs matched on 16 regression files. The candidate is included for reproducibility, outside `final_app/`. Do not replace the V2 weights with it by filename or based on data volume alone. See the detailed report in `evidence/`.

## Project chronology

1. Initial quality checks accepted speech too often. Added conservative three-way AST detection with sliding windows.
2. Forceful and soft cough examples could be mistaken for throat clearing. Added CED-Tiny and YAMNet corroboration, then the HeAR event classifier and the Final separate-event logic.
3. The Gradio preview had a playback problem. A temporary extra preview was introduced. The final interface uses only the built-in player after playback worked there. One laptop preview issue involved sound failing and playback jumping while the phone public-link preview worked. Recognition was prioritized and that specific laptop jump issue was deferred.
4. Milestone 1 saved the single-player detector before wet/dry work. Milestone 2 saved the working wet/dry baseline before the later sensitivity update. The Cough Summary was split from technical audio details, and the Presentation examples area and alarming emergency output were removed.
5. The guided interface made review and trim precede Analyze and made technical details optional. SemiFinal captured this plus the initial progress display before the prompt and About additions.
6. Final added a professional About flowchart, removed the static bar in favor of elapsed seconds, and restricted prompt generation to Accepted and Uncertain. Both the installed app and Final archive include the eligibility fix.
7. Three local Ollama experiments were built and tested separately. See `OLLAMA-TRIALS.md`.

## Presentation outline and demo

Open with the difference between recording quality, cough presence and acoustic type. Show the guided workflow. Explain why the system looks at overlapping windows and corroborates an event across models. Describe transfer learning and what was trained. Label results as standalone vs full app and disclose wet/dry coverage. Show a saved accepted cough, open the optional report and spectrogram, then run a silence or clipping control and show the rejection reason and absence of Gemini chat and the PDF download button. Use a throat clear to demonstrate Uncertain. Keep saved inputs available because the presentation microphone may behave differently.

## Original technical sources

[AST paper](https://arxiv.org/abs/2104.01778) · [AST checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-12-12-0.447) · [CED-Tiny](https://huggingface.co/mispeech/ced-tiny) · [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) · [YAMNet ONNX export](https://huggingface.co/audiomagic/yamnet-onnx) · [HeAR paper](https://arxiv.org/abs/2403.02522) · [HeAR PyTorch](https://huggingface.co/google/hear-pytorch) · [VocalSound](https://github.com/YuanGongND/vocalsound) · [COUGHVID dataset](https://doi.org/10.5281/zenodo.4048312) · [COUGHVID paper](https://doi.org/10.1038/s41597-021-00937-4)
