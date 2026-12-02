# CoughSense AI

CoughSense AI checks a 3–5 second recording for cough sounds. It checks recording quality, looks for overlapping acoustic evidence, and describes an accepted cough as wet-sounding, dry-sounding, or unclear. The app reports what it heard and where it was uncertain. It cannot determine the cause or severity of a cough or screen for disease.

**Record or upload → preview or trim → analyze → review the summary and optional technical details**

## Run locally on Windows

Use Python 3.11. Before preparing the models, obtain access to [Google HeAR](https://huggingface.co/google/hear-pytorch) and authenticate with Hugging Face. With older versions of the Hugging Face CLI, the sign-in command is `huggingface-cli login`.

```powershell
git clone https://github.com/MustafaRizzvi/CoughSense-AI.git
Set-Location CoughSense-AI
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe app.py
```

Open the local Gradio URL printed in the terminal. The app binds to this computer by default. The first setup downloads pretrained AST and HeAR into the Hugging Face cache and fetches the two pinned ONNX checkpoints into `models/`, where their checksums are verified. The two CoughSense classifier weights are in the repository.

## Outputs

- **Cough Summary** gives the detected result and sound description first.
- **Audio Quality Report** explains decisions and shows signal measurements and model scores.
- **Log-Mel Spectrogram** shows sound energy over time and frequency.
- **Create a chatbot prompt** is available after Accepted or Uncertain results. It combines findings and optional self-reported details as copyable browser-generated text. Those details do not affect acoustic detection.

## Ollama experiment

The independent experiment compares three ways to send cough evidence to `qwen3.5:4b-q4_K_M`: a spectrogram, numerical features, and features plus labeled neighbors. The main app uses its dedicated audio models. With Ollama running locally:

```powershell
ollama pull qwen3.5:4b-q4_K_M
.\.venv\Scripts\python.exe experiments/ollama/trial_app.py
```

The [trial comparison](docs/OLLAMA-TRIALS.md) explains the methods, limitations and laptop results. The [full trial CSV](docs/evidence/ollama-laptop-results.csv) has 99 decisions.

## Project documentation

- [Project guide, model design and evaluation](docs/PROJECT-GUIDE.md)
- [Research scripts and candidate model](research/README.md)
- [VocalSound](https://github.com/YuanGongND/vocalsound), [COUGHVID](https://doi.org/10.5281/zenodo.4048312), [AST](https://arxiv.org/abs/2104.01778), [CED-Tiny](https://huggingface.co/mispeech/ced-tiny), [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), and [HeAR](https://arxiv.org/abs/2403.02522)
