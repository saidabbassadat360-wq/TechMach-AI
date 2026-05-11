from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import google.genai as genai
from PIL import Image
import base64
import io
import os
import json
import re
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

app = Flask(__name__)
CORS(app)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

analysis_history = []

def image_from_base64(b64_string):
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    img_bytes = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(img_bytes))

def pil_to_part(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    return {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(buf.read()).decode()}}

def analyze_image(image, tone="emotional", question=None):
    tone_instructions = {
        "emotional": "Write with deep emotion and feeling.",
        "funny": "Write in a humorous and lighthearted way.",
        "dramatic": "Write dramatically like a movie narrator.",
        "formal": "Write in a professional and formal tone.",
        "kids": "Write in a simple fun way for children.",
        "detective": "Write like a detective solving a mystery."
    }

    tone_text = tone_instructions.get(tone, tone_instructions["emotional"])

    prompt = f"""
You are an advanced AI image analyst. Analyze this image and respond ONLY in valid JSON format with these exact keys:

{{
  "caption": "One sentence factual caption of the image",
  "summary": "3-5 line descriptive summary of the scene",
  "objects": ["list", "of", "visible", "objects"],
  "emotion": "Estimated emotional tone or atmosphere of the scene",
  "scene_type": "Scene classification: classroom/office/street/park/event/indoor/outdoor/crowd/other",
  "story": "A short creative story inspired by this scene. {tone_text}",
  "confidence": 92,
  "image_quality": "Assessment: clear/blurry/dark/bright/low-light/partially visible",
  "keywords": ["important", "highlight", "keywords", "from", "analysis"]
}}

Return ONLY the JSON object. No markdown, no extra text.
"""
    if question:
        prompt += f"\n\nAlso answer this follow-up question about the image: {question}\nAdd a key 'followup_answer' to your JSON response."

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[prompt, pil_to_part(image)]
    )
    text = response.text.strip()
    text = re.sub(r"```json|```", "", text).strip()
    return json.loads(text)

def compare_images(image1, image2):
    prompt = """
Compare these two images and respond ONLY in valid JSON:
{
  "image1_caption": "caption of first image",
  "image2_caption": "caption of second image",
  "brightness_comparison": "which is brighter and by how much",
  "mood_comparison": "mood difference between the two",
  "scene_comparison": "scene type differences",
  "crowd_comparison": "crowd level differences",
  "key_differences": ["difference 1", "difference 2", "difference 3"],
  "similarity_score": 75
}
Return ONLY the JSON object.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[prompt, pil_to_part(image1), pil_to_part(image2)]
    )
    text = response.text.strip()
    text = re.sub(r"```json|```", "", text).strip()
    return json.loads(text)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        data = request.json
        image = image_from_base64(data["image"])
        tone = data.get("tone", "emotional")
        question = data.get("question", None)

        result = analyze_image(image, tone, question)
        result["timestamp"] = datetime.now().strftime("%H:%M:%S")
        result["thumbnail"] = data["image"][:100]

        analysis_history.insert(0, {
            "caption": result.get("caption", ""),
            "emotion": result.get("emotion", ""),
            "timestamp": result["timestamp"],
            "thumbnail": data["image"]
        })
        if len(analysis_history) > 5:
            analysis_history.pop()

        return jsonify({"success": True, "result": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/compare", methods=["POST"])
def compare():
    try:
        data = request.json
        image1 = image_from_base64(data["image1"])
        image2 = image_from_base64(data["image2"])
        result = compare_images(image1, image2)
        return jsonify({"success": True, "result": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/history", methods=["GET"])
def history():
    return jsonify({"success": True, "history": analysis_history})

if __name__ == "__main__":
    import webbrowser
    webbrowser.open('http://127.0.0.1:5000/')
    app.run(debug=True)