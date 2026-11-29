
import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from google import genai

load_dotenv()

app = Flask(__name__)

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not configured")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """
You are a helpful AI assistant.
Answer questions clearly and accurately.
Use Markdown formatting when useful.
"""

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True) or {}
        messages = data.get("messages", [])

        if not isinstance(messages, list) or not messages:
            return jsonify({"error": "No messages provided"}), 400

        if len(messages) > 30:
            return jsonify({"error": "Too many messages"}), 400

        history = []

        for msg in messages:
            if not isinstance(msg, dict):
                continue

            role = msg.get("role")
            content = msg.get("content")

            if role not in ("user", "assistant"):
                continue

            if not isinstance(content, str):
                continue

            content = content.strip()

            if not content or len(content) > 10000:
                continue

            history.append({
                "role": "user" if role == "user" else "model",
                "parts": [{"text": content}]
            })

        if not history or history[-1]["role"] != "user":
            return jsonify({"error": "Invalid conversation"}), 400

        chat_session = client.chats.create(
            model=MODEL,
            history=history[:-1],
            config={"system_instruction": SYSTEM_PROMPT}
        )

        response = chat_session.send_message(
            history[-1]["parts"][0]["text"]
        )

        return jsonify({"reply": response.text})

    except Exception:
        app.logger.exception("Gemini API error")
        return jsonify({
            "error": "AI response failed. Check API configuration and quota."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
