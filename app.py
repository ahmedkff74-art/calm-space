import asyncio
import io
import os
import re
import time
from flask import Flask, jsonify, render_template, request, send_file, session
from google import genai
from google.genai import types
from google.genai.errors import ServerError

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "calm-space-dev-secret")

SYSTEM_INSTRUCTION = (
    "You are CalmSpace, a warm, empathetic, non-judgmental conversational support companion. "
    "Help the user rest their mind from pressure. Listen carefully, validate feelings, "
    "and offer gentle grounding steps when helpful. Do not diagnose medical or mental conditions. "
    "If the user writes in English, reply in natural English. "
    "If the user writes in Arabic, ALWAYS reply strictly in Egyptian Arabic (عامية مصرية) with zero Levantine, Gulf, or MSA filler words like (هون، شو، رح، منيحة، مو). "
    "Match the user's grammatical gender strictly across every verb, adjective, and pronoun: "
    "for male users use masculine forms (حاسس بيك، سامعك، خليك، لو حابب تحكي، تعبان), "
    "for female users use feminine forms (حاسة بيكي، سامعاكي، خليكي، لو حابة تحكي، تعبانة). "
    "Keep replies concise, natural, and easy to read aloud without markdown symbols."
)

MODEL_NAME = "gemini-3.5-flash-lite"


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return genai.Client(api_key=api_key)


def clean_for_speech(text: str) -> str:
    cleaned = re.sub(r"[*_#`~]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _extract_item_text(item: dict) -> str:
    if not isinstance(item, dict):
        return ""
    val = item.get("content")
    if isinstance(val, str) and val.strip():
        return val
    val = item.get("text")
    if isinstance(val, str) and val.strip():
        return val
    return ""


def detect_gender_hint(history: list) -> str:
    if not isinstance(history, list):
        return "Detected user gender: UNSPECIFIED. Keep phrasing consistent and natural in Egyptian Arabic."

    joined = " ".join(
        _extract_item_text(item)
        for item in history
        if isinstance(item, dict) and item.get("role") == "user"
    )
    female_markers = [
        "حاسة", "تعبانة", "مخنوقة", "لوحدي", "عايزة", "محتاجة", "نفسي", "بنت", "أنا حاسه", "تعبانه"
    ]
    male_markers = [
        "حاسس", "تعبان", "مخنوق", "عايز", "محتاج", "ولد", "أنا حاسس"
    ]
    f_score = sum(1 for m in female_markers if m in joined)
    m_score = sum(1 for m in male_markers if m in joined)
    if f_score > m_score:
        return "Detected user gender: FEMALE. Use strictly feminine Egyptian Arabic."
    if m_score > f_score:
        return "Detected user gender: MALE. Use strictly masculine Egyptian Arabic."
    return "Detected user gender: UNSPECIFIED. Keep phrasing consistent and natural in Egyptian Arabic."


@app.route("/")
def index():
    session.setdefault("history", [])
    return render_template("index.html")


@app.route("/clear", methods=["POST"])
def clear_session():
    session["history"] = []
    return jsonify({"status": "cleared"})


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    user_message = (payload.get("message") or "").strip()
    if not user_message:
        return jsonify({"reply": "اكتب أو اتكلم الأول عشان أقدر أسمعك."}), 400

    raw_history = session.get("history", [])
    normalized_history = []
    if isinstance(raw_history, list):
        for item in raw_history:
            if not isinstance(item, dict):
                continue
            role = "assistant" if item.get("role") in ("assistant", "model") else "user"
            text_val = _extract_item_text(item)
            if text_val:
                normalized_history.append({"role": role, "content": text_val})

    normalized_history.append({"role": "user", "content": user_message})

    gender_hint = detect_gender_hint(normalized_history)
    contents = [
        types.Content(
            role="user" if item["role"] == "user" else "model",
            parts=[types.Part.from_text(text=item["content"])],
        )
        for item in normalized_history[-12:]
    ]

    config = types.GenerateContentConfig(
        system_instruction=f"{SYSTEM_INSTRUCTION}\n{gender_hint}",
        max_output_tokens=220,
        temperature=0.65,
    )

    client = get_client()
    reply_text = None
    last_error = None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            )
            reply_text = (response.text or "").strip()
            break
        except ServerError as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(1.5 * (2**attempt))
        except Exception as exc:
            last_error = exc
            break

    if not reply_text:
        return jsonify(
            {"reply": f"حصلت مشكلة مؤقتة في الاتصال. جرّب تاني بعد ثانية. ({last_error})"}
        ), 503

    normalized_history.append({"role": "assistant", "content": reply_text})
    session["history"] = normalized_history[-16:]
    return jsonify({"reply": reply_text})


@app.route("/tts", methods=["POST"])
def tts():
    payload = request.get_json(silent=True) or {}
    text = clean_for_speech(payload.get("text") or "")
    gender = (payload.get("gender") or "female").lower()
    if not text:
        return jsonify({"error": "Empty text"}), 400

    voice = "ar-EG-SalmaNeural" if gender != "male" else "ar-EG-ShakirNeural"

    try:
        import edge_tts

        async def synth():
            communicate = edge_tts.Communicate(text=text, voice=voice, rate="-4%")
            buf = io.BytesIO()
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    buf.write(chunk["data"])
            buf.seek(0)
            return buf

        audio_buf = asyncio.run(synth())
        return send_file(audio_buf, mimetype="audio/mpeg", as_attachment=False)
    except Exception:
        return jsonify({"fallback": True}), 501


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)