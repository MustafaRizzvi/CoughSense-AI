import logging

import gradio as gr

from audio_analysis import analyze_audio
from cough_summary import summarize_cough


def _inspect_recording(audio_path):
    if audio_path is None:
        reason = "Please record or upload audio."
        return {"status": "NO_AUDIO", "reason": reason}, reason, None
    try:
        result = analyze_audio(audio_path, spectrogram_path=None, include_cough_type=True)
    except Exception:
        logging.getLogger(__name__).exception("Could not process recording")
        return (
            {"status": "UNCERTAIN", "reason": "Audio processing failed."},
            "UNCERTAIN\nAudio processing failed. Please try again.",
            None,
        )

    report = [result["status"], result["reason"]]
    if result["status"] == "UNCERTAIN" and result["evidence"] is not None:
        report.append("The recording passed the audio quality checks. You can download this sample for review.")
    if "review_error" in result:
        report.append(result["review_error"])
    if "sample_rate" in result:
        report.extend([
            "",
            f"Duration: {result['duration']:.2f} s",
            f"RMS amplitude: {result['rms']:.4f}",
            f"Acoustic contrast: {result['contrast_db']:.2f} dB",
            f"Clipping ratio: {result['clipping_ratio']:.3%}",
            f"Spectral flux: {result['spectral_flux']:.3f}",
        ])
    stretch = result.get("loudest_stretch")
    if stretch is not None:
        report.append(f"Loudest stretch: peaked at {stretch['peak_s']:.2f} s and lasted {stretch['duration_s']:.2f} s")
    evidence = result["evidence"]
    if evidence is not None:
        report.extend([
            "",
            "AST acoustic scores",
            "Range (s)        Cough   Throat clearing   Speech",
        ])
        for row in evidence["windows"]:
            report.append(
                f"{row['start_s']:>5.2f}–{row['end_s']:<5.2f}    "
                f"{row['cough']:.3f}   {row['throat_clearing']:>10.3f}       {row['speech']:.3f}"
            )
        whole = evidence["whole_recording"]
        report.append(
            f"Full clip        {whole['cough']:.3f}   "
            f"{whole['throat_clearing']:>10.3f}       {whole['speech']:.3f}"
        )
    review = result.get("second_opinion")
    if review is not None:
        report.extend(["", "Cough review", "Model   Range (s)        Cough   Throat clearing   Speech"])
        for model, row in (("CED", review["focused"]), ("CED", review["context"]), ("YAMNet", review["yamnet"])):
            if row is None:
                continue
            report.append(
                f"{model:<6}  {row['start_s']:>5.2f}–{row['end_s']:<5.2f}    "
                f"{row['cough']:.3f}   {row['throat_clearing']:>10.3f}       {row['speech']:.3f}"
            )
    centered = result.get("cough_event_review", {})
    if "context" in centered:
        report.extend(["", "Additional cough event", "Model   Range (s)        Cough   Throat clearing   Speech"])
        for model, row in (("CED", centered["context"]), ("YAMNet", centered["yamnet"])):
            report.append(
                f"{model:<6}  {row['start_s']:>5.2f}–{row['end_s']:<5.2f}    "
                f"{row['cough']:.3f}   {row['throat_clearing']:>10.3f}       {row['speech']:.3f}"
            )
    if "event_review_error" in result:
        report.append(result["event_review_error"])
    if "plot_error" in result:
        report.append(result["plot_error"])
    return result, "\n".join(report), result["spectrogram"]


def process_cough(audio_path):
    result, report, spectrogram = _inspect_recording(audio_path)
    return report, spectrogram, summarize_cough(result)


PAGE_STYLE = """
<style>
#coughsense {
    max-width: 900px;
    margin: clamp(12px, 5vw, 56px) auto;
    padding: 0 4px;
    gap: 20px;
}
#coughsense-title h1 {
    font-size: clamp(2rem, 5vw, 3rem);
    letter-spacing: -0.04em;
    margin: 0 0 0.2em;
}
#coughsense-title p {
    color: var(--body-text-color-subdued);
    margin: 0;
}
#coughsense-summary {
    line-height: 1.55;
    padding: 14px 16px;
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    background: var(--background-fill-secondary);
}

#coughsense-timer:not(.is-working) { display: none; }
#coughsense-timer { margin-top: 4px; color: var(--body-text-color-subdued); }
#coughsense-timer [role="status"] { display: inline; }
#coughsense-timer [data-elapsed] { font-variant-numeric: tabular-nums; margin-left: 0.5em; }

#coughsense-flow-scroll {
    overflow-x: auto;
    padding: 4px 4px 12px;
}
#coughsense-flow {
    display: grid;
    grid-template-columns: repeat(4, minmax(132px, 1fr));
    gap: 30px;
    list-style: none;
    margin: 0;
    padding: 0;
}
#coughsense-flow li {
    position: relative;
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-top: 3px solid var(--color-accent);
    border-radius: 9px;
    padding: 12px;
}
#coughsense-flow li:not(:last-child)::after {
    content: "";
    position: absolute;
    top: 50%;
    left: calc(100% + 7px);
    width: 16px;
    height: 10px;
    transform: translateY(-50%);
    background: var(--color-accent);
    clip-path: polygon(0 40%, 65% 40%, 65% 0, 100% 50%, 65% 100%, 65% 60%, 0 60%);
}
#coughsense-flow span { display: block; margin-top: 5px; }
#coughsense-chatbot-options:not(:has([data-cough-prompt-eligible])) { display: none; }
</style>
"""


TIMER_START = """(audio) => {
    const panel = document.getElementById("coughsense-timer");
    if (!panel) return [audio];
    clearInterval(panel.timer);
    const started = performance.now();
    const time = panel.querySelector("[data-elapsed]");
    const tick = () => {
        time.textContent = Math.floor((performance.now() - started) / 1000) + " s elapsed";
    };
    tick();
    panel.classList.add("is-working");
    panel.timer = setInterval(tick, 250);
    return [audio];
}"""

TIMER_STOP = """() => {
    const panel = document.getElementById("coughsense-timer");
    if (panel) {
        clearInterval(panel.timer);
        panel.classList.remove("is-working");
    }
    return [];
}"""

BUILD_CHATBOT_PROMPT = """(finding, duration, symptoms, exposures) => {
    if (!finding) return [""];
    const reported = (items) => items?.length ? items.join(", ") : "Not provided";
    const prompt = [
        "I would like help understanding my cough and deciding what to do next.",
        "",
        "CoughSense AI observation: " + finding,
        "How long I have had the cough: " + (duration || "Not provided"),
        "Symptoms I noticed: " + reported(symptoms),
        "Possible triggers or exposures I noticed: " + reported(exposures),
        "",
        "Treat the CoughSense result as a limited observation and my selections as unconfirmed context. " +
        "Ask me any important follow-up questions, then explain plausible possibilities in plain language " +
        "and summarize what seems most likely and what remains uncertain. " +
        "Explain reasonable next steps and which symptoms would warrant urgent care. " +
        "Base any urgency on symptoms I report. Avoid a definitive diagnosis from the CoughSense observation.",
    ];
    return [prompt.join("\\n")];
}"""

ABOUT_DIAGRAM = """
<div id="coughsense-flow-scroll" role="region" aria-label="Analysis workflow" tabindex="0">
  <ol id="coughsense-flow" role="list">
    <li><strong>Record or upload</strong><span>Capture, preview, and trim a short recording.</span></li>
    <li><strong>Check audio quality</strong><span>Check the length, silence, and clipping.</span></li>
    <li><strong>Analyze cough sounds</strong><span>Detect cough evidence and assess whether it sounds wet or dry.</span></li>
    <li><strong>Review results</strong><span>Read the summary, inspect details, or copy a discussion prompt.</span></li>
  </ol>
</div>
"""


def _recording_ready(audio_path):
    return (
        gr.update(visible=bool(audio_path)),
        gr.update(visible=False),
        "",
        None,
        "",
        *_closed_details(),
        "",
        "",
        None,
        [],
        [],
        "",
    )


def _closed_details():
    return (
        gr.update(visible=False),
        gr.update(visible=False),
        False,
        False,
        "Show Audio Quality Report",
        "Show Log-Mel Spectrogram",
    )


def _cough_finding(result):
    status = result.get("status")
    if status == "UNCERTAIN":
        return "Cough detection was inconclusive. No cough type was assessed."
    if status != "ACCEPTED":
        return ""
    description = {
        "dry": "It sounded dry.",
        "wet": "It sounded wet.",
        "leans_dry": "It sounded possibly dry, with low confidence.",
        "leans_wet": "It sounded possibly wet, with low confidence.",
    }.get(result.get("cough_type"), "It was unclear whether it sounded wet or dry.")
    return f"CoughSense AI detected a cough. {description}"


def _analyze_for_review(audio_path):
    result, report, spectrogram = _inspect_recording(audio_path)
    return report, spectrogram, summarize_cough(result), (audio_path, _cough_finding(result))


def _show_current_results(audio_path, analysis):
    analyzed_path, finding = analysis or (None, "")
    current = bool(audio_path) and audio_path == analyzed_path
    finding = finding if current else ""
    return (
        gr.update(visible=current),
        *_closed_details(),
        '<span data-cough-prompt-eligible hidden></span>' if finding else "",
        finding,
        "",
    )


def _toggle_details(is_open, label):
    action = "Show" if is_open else "Hide"
    return gr.update(visible=not is_open), not is_open, f"{action} {label}"


with gr.Blocks(title="CoughSense AI") as demo:
    analysis_result = gr.State()
    report_open = gr.State(False)
    spectrogram_open = gr.State(False)
    with gr.Column(elem_id="coughsense"):
        gr.HTML(
            "<h1>CoughSense AI</h1><p>Record or upload a 3–5 second cough.</p>",
            elem_id="coughsense-title",
            head=PAGE_STYLE,
            container=False,
        )
        with gr.Tab("Analyze"):
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Cough recording",
                buttons=["download"],
                editable=True,
            )
            with gr.Group(visible=False) as review_panel:
                gr.Markdown("Play your recording or use the scissors to trim it.")
                with gr.Row():
                    try_again = gr.Button("Try again")
                    analyze_button = gr.Button("Analyze recording", variant="primary")
                gr.HTML(
                    '<div role="status">Analyzing recording…</div>'
                    '<span data-elapsed aria-hidden="true">0 s elapsed</span>',
                    elem_id="coughsense-timer",
                    container=False,
                )
            with gr.Group(visible=False) as results:
                with gr.Column(elem_id="coughsense-summary"):
                    gr.Markdown("## Cough Summary")
                    summary_output = gr.Markdown()
                with gr.Column(elem_id="coughsense-chatbot-options"):
                    prompt_eligibility = gr.HTML(container=False)
                    with gr.Accordion("Create a chatbot prompt", open=False):
                        gr.Markdown(
                            "Add anything you noticed, then copy the prompt into ChatGPT, Claude, Gemini, "
                            "or another chatbot. Review your selections before sharing."
                        )
                        cough_finding = gr.Textbox(visible=False)
                        cough_duration = gr.Dropdown(
                            ["Today", "A few days", "One to three weeks", "More than three weeks", "Unsure"],
                            label="How long have you had the cough?",
                        )
                        with gr.Row():
                            symptoms = gr.CheckboxGroup(
                                ["Sore throat", "Runny or stuffy nose", "Fever", "Mucus when coughing",
                                 "Wheezing", "Shortness of breath"],
                                label="Symptoms you noticed",
                            )
                            exposures = gr.CheckboxGroup(
                                ["Cold drink before coughing", "Possibly unsafe drinking water",
                                 "Choking or coughing while drinking", "Smoke, dust, or strong smells",
                                 "Cold air or exercise", "Recent contact with someone who was ill"],
                                label="Possible triggers or exposures",
                            )
                        generate_prompt = gr.Button("Generate prompt", variant="primary")
                        prompt_output = gr.Textbox(
                            label="Chatbot prompt", buttons=["copy"], lines=8, interactive=False, elem_id="chatbot-prompt",
                        )
                report_toggle = gr.Button("Show Audio Quality Report", size="sm")
                with gr.Group(visible=False) as report_details:
                    report_output = gr.Textbox(show_label=False, lines=12, interactive=False)
                spectrogram_toggle = gr.Button("Show Log-Mel Spectrogram", size="sm")
                with gr.Group(visible=False) as spectrogram_details:
                    spectrogram_output = gr.Image(show_label=False, type="filepath", interactive=False)
        with gr.Tab("About"):
            gr.Markdown(
                "## About CoughSense AI\n"
                "CoughSense AI analyzes short recordings for cough sounds. When there is enough evidence, "
                "it describes whether the cough sounds wet or dry. The summary indicates when the evidence is inconclusive."
            )
            gr.HTML(ABOUT_DIAGRAM, container=False)
            gr.Markdown(
                "The Audio Quality Report shows the recording checks and model scores. "
                "The Log-Mel Spectrogram displays how sound energy varies across frequencies over time. "
                "You can combine the cough findings with symptoms or possible exposures you report "
                "to create a chatbot prompt when analysis detects a cough or returns an uncertain result. "
                "CoughSense AI cannot determine the cause of a cough or screen for disease."
            )

    generate_prompt.click(
        fn=None, js=BUILD_CHATBOT_PROMPT,
        inputs=[cough_finding, cough_duration, symptoms, exposures], outputs=prompt_output,
        queue=False, api_visibility="private",
    )
    gr.on(
        [cough_duration.change, symptoms.change, exposures.change], fn=None,
        js='() => [""]', outputs=prompt_output, queue=False, api_visibility="private",
    )

    report_toggle.click(
        fn=lambda is_open: _toggle_details(is_open, "Audio Quality Report"),
        inputs=report_open, outputs=[report_details, report_open, report_toggle],
        queue=False, api_visibility="private",
    )
    spectrogram_toggle.click(
        fn=lambda is_open: _toggle_details(is_open, "Log-Mel Spectrogram"),
        inputs=spectrogram_open, outputs=[spectrogram_details, spectrogram_open, spectrogram_toggle],
        queue=False, api_visibility="private",
    )
    detail_controls = [
        report_details, spectrogram_details, report_open, spectrogram_open, report_toggle, spectrogram_toggle,
    ]
    reset_outputs = [
        review_panel, results, report_output, spectrogram_output, summary_output, *detail_controls,
        prompt_eligibility, cough_finding, cough_duration, symptoms, exposures, prompt_output,
    ]
    audio_input.change(
        fn=_recording_ready, inputs=audio_input, outputs=reset_outputs,
        queue=False,
        api_visibility="private",
    )
    try_again.click(
        fn=lambda: (None, *_recording_ready(None)),
        outputs=[audio_input, *reset_outputs],
        queue=False,
        api_visibility="private",
    )
    analysis = analyze_button.click(
        fn=_analyze_for_review,
        inputs=audio_input,
        outputs=[report_output, spectrogram_output, summary_output, analysis_result],
        api_name="process_cough",
        js=TIMER_START,
        show_progress="hidden",
    )
    analysis.then(
        fn=None, js=TIMER_STOP, queue=False, api_visibility="private",
    )
    analysis.success(
        fn=_show_current_results,
        inputs=[audio_input, analysis_result],
        outputs=[results, *detail_controls, prompt_eligibility, cough_finding, prompt_output],
        queue=False,
        api_visibility="private",
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
