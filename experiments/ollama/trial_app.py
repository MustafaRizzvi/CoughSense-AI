import gradio as gr

from ollama_audio import MODEL, MODES, analyze


def run_trial(recording, method):
    try:
        return analyze(recording, method)
    except ValueError as error:
        return f"UNAVAILABLE — {error}", None, ""


with gr.Blocks(title="CoughSense Ollama Trials") as demo:
    gr.Markdown(
        "# CoughSense Ollama Trials\n"
        f"Local model: `{MODEL}`. This test compares three ways to **detect a cough sound**."
    )
    recording = gr.Audio(sources=["microphone", "upload"], label="Record or upload 3–5 seconds",
                         type="filepath", editable=True)
    method = gr.Radio(
        MODES, value=MODES[0], label="Trial method",
        info="Keep the same recording loaded to compare all three decisions.",
    )
    run = gr.Button("Run selected trial", variant="primary")
    decision = gr.Textbox(label="Trial decision", interactive=False)
    with gr.Accordion("Evidence and elapsed time", open=False):
        details = gr.Textbox(label="Trial details", lines=10, interactive=False)
        picture = gr.Image(label="Input spectrogram", interactive=False)
    run.click(run_trial, inputs=[recording, method], outputs=[decision, picture, details])
    gr.on([recording.change, method.change], fn=lambda: ("", None, ""),
          outputs=[decision, picture, details], queue=False, api_visibility="private")


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, inbrowser=True)
