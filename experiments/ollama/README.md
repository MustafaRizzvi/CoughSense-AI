# CoughSense Ollama Trials

Open Ollama, then run `.\.venv\Scripts\python.exe experiments/ollama/trial_app.py` from the repository root. Keep the terminal open while testing. The trial app opens in your browser and sends requests to Ollama on this computer.

Record or upload one 3–5 second clip. Choose a method and click **Run selected trial**. Wait for the decision, then switch methods without replacing the clip. Open **Evidence and elapsed time** to compare what each method used and its runtime.

1. **Spectrogram image** gives Qwen a visual representation of the recording.
2. **Numerical sound features** gives Qwen measured timing, energy, and frequency features from the recording.
3. **Labeled feature neighbors** adds close matches from a prebuilt index of public VocalSound recordings. The index contains numeric features and labels. Qwen makes the final classification.

The three modes test cough presence. Each uses the same installed Qwen 3.5 model and applies the same length, silence, and clipping checks. The modes have no wet/dry or medical prediction. The original CoughSense Final app remains available separately.

The feature index holds 600 labeled clips from 100 public VocalSound speakers. Your trial clips are separate from the reference index. The first run may take longer while Ollama loads the model. Compare a quiet cough, a forceful cough, talking, throat clearing, and background noise. Record the decision and elapsed time for each method on the same clip.

The included smoke-test CSV lists decisions and end-to-end elapsed times for six saved clips. These are spot checks, and Qwen's evidence labels are qualitative. The first visual request timed out during setup. The later full run completed on the installed model.

[Qwen3.5 model listing](https://ollama.com/library/qwen3.5:4b-q4_K_M) · [VocalSound dataset and authors](https://github.com/YuanGongND/vocalsound)
