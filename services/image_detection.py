"""Vision-model integration for wheat disease detection from image bytes."""

import ollama


def diagnose_images(image_bytes: bytes | None) -> str:
    """Ask the local Llava model to identify the visible plant disease."""
    if image_bytes is None:
        return "Unknown"

    response = ollama.chat(
        model="llava",
        messages=[
            {
                "role": "user",
                "content": "What disease or condition do you see on this plant, if any? Answer with just the name.",
                "images": [image_bytes],
            }
        ],
    )
    return response["message"]["content"]
