import gradio as gr
import requests
from fastapi import FastAPI

# Ollama local API endpoint
LOCAL_OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"

def generate_text(prompt: str, model_name: str):
    if not prompt.strip():
        return "⚠️ Please enter a prompt."

    try:
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False
        }

        response = requests.post(LOCAL_OLLAMA_ENDPOINT, json=payload)
        response.raise_for_status()

        return response.json().get(
            "response",
            "⚠️ No response returned from the model."
        )

    except requests.exceptions.ConnectionError:
        return "❌ Ollama is not running. Please start it using `ollama serve`."
    except Exception as e:
        return f"❌ Error: {str(e)}"

# Model selection (local only)
model_dropdown = gr.Dropdown(
    choices=["qwen3:0.6b"],
    value="qwen3:0.6b",
    label="Select Local Model"
)

# Gradio interface
gui = gr.Interface(
    fn=generate_text,
    inputs=[
        gr.Textbox(
            lines=5,
            label="Your Prompt",
            placeholder="Ask your local AI assistant..."
        ),
        model_dropdown
    ],
    outputs=gr.Textbox(
        label="AI Assistant Response",
        lines=12,
        max_lines=20,
        show_copy_button=True,
        autoscroll=True
    ),
    title="🧠 Local AI Assistant (Ollama + Gradio)",
    description="A fully local AI assistant powered by qwen3:0.6b running on Ollama.",
    theme="gradio/soft"
)

# FastAPI app
app = FastAPI(title="Local AI Assistant API")
app = gr.mount_gradio_app(app, gui, path="/")
