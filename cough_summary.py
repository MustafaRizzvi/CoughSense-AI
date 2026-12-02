"""Plain-language interpretation of a cough sound."""


def summarize_cough(result):
    status = result.get("status", "UNCERTAIN")
    if status == "NO_AUDIO":
        return "Record or upload a cough to see an interpretation."
    if status == "REJECTED":
        return "Cough type could not be assessed from this recording. See the Audio Quality Report for details."
    if status == "UNCERTAIN":
        return "Cough detection inconclusive. The app did not assess the cough type."

    cough_type = result.get("cough_type")
    detection = "Cough detected.\n\n"
    if cough_type == "dry":
        return detection + (
            "Dry-sounding cough. The sound more closely matches the dry cough examples the model learned from.\n\n"
            "Sound alone cannot confirm whether mucus is present or identify the cause of the cough."
        )
    if cough_type == "wet":
        return detection + (
            "Wet-sounding cough. The sound more closely matches the wet cough examples the model learned from.\n\n"
            "Sound alone cannot confirm whether mucus is present or identify the cause of the cough."
        )
    if cough_type in {"leans_dry", "leans_wet"}:
        direction = "dry" if cough_type == "leans_dry" else "wet"
        return detection + (
            f"Tentative match: {direction}-sounding cough. The audio matches that pattern slightly more closely.\n\n"
            "There is too much uncertainty to confirm the cough type, and the recording cannot identify its cause."
        )
    if cough_type == "unavailable":
        return detection + "The cough-type model could not run for this recording."
    return detection + "The model could not reliably tell whether it sounded wet or dry."
