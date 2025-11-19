import base64
from io import BytesIO

from flask import Flask, request, jsonify
from google import genai
from google.genai import types
from PIL import Image
from flask_cors import CORS

# =============================================
#  Gemini / Imagen API configuration
# =============================================
#  Replace YOUR_API_KEY_HERE with your real API key
GEMINI_API_KEY = "AIzaSyC1ag0dJ8CYroEXVXwRL6L7xqRS36KUQqY"

if not GEMINI_API_KEY or GEMINI_API_KEY == "YOUR_API_KEY_HERE":
    raise RuntimeError("Please edit server.py and set GEMINI_API_KEY to your real Gemini API key.")

client = genai.Client(api_key=GEMINI_API_KEY)

app = Flask(__name__)
# Allow requests from file:// and any localhost origin
CORS(app, resources={r"/*": {"origins": "*"}})


@app.route("/generate", methods=["POST"])
def generate():
    """
    Endpoint for text-and-image-to-image editing using Gemini.

    Expects:
      - form field "prompt": text instructions
      - one or more files under "images": JPG/PNG/WEBP
    """
    prompt = request.form.get("prompt", "").strip()
    files = request.files.getlist("images")

    if not prompt:
        return jsonify({"error": "Missing prompt"}), 400
    if not files:
        return jsonify({"error": "Please upload at least one image"}), 400

    contents = [prompt]

    # Convert uploaded files into PIL Image objects
    for f in files:
        try:
            img = Image.open(f.stream)
            contents.append(img)
        except Exception as e:
            return jsonify({"error": f"Could not read image {f.filename}: {e}"}), 400

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=contents,
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"]
            ),
        )
    except Exception as e:
        return jsonify({"error": f"Gemini API error: {e}"}), 500

    # Extract first image from response
    image_b64 = None
    try:
        candidate = response.candidates[0]
        for part in candidate.content.parts:
            inline = getattr(part, "inline_data", None)
            if inline is not None and inline.data:
                image_bytes = inline.data
                image_b64 = base64.b64encode(image_bytes).decode("utf-8")
                break
    except Exception as e:
        return jsonify({"error": f"Error reading response: {e}"}), 500

    if not image_b64:
        return jsonify({"error": "No image returned from Gemini"}), 500

    return jsonify({"image_base64": image_b64})


@app.route("/generate_imagen", methods=["POST"])
def generate_imagen():
    """
    Endpoint for high-quality text-to-image generation using Imagen 4.

    Note:
      - Currently uses only the final prompt text.
      - Any uploaded images are ignored by this route.
    """
    prompt = request.form.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "Missing prompt"}), 400

    try:
        response = client.models.generate_images(
            model="imagen-4.0-generate-001",
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
            ),
        )
    except Exception as e:
        return jsonify({"error": f"Imagen API error: {e}"}), 500

    try:
        if not response.generated_images:
            return jsonify({"error": "No image returned from Imagen"}), 500

        generated = response.generated_images[0]
        # generated.image.image_bytes is raw bytes for the PNG/JPEG
        image_bytes = generated.image.image_bytes
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    except Exception as e:
        return jsonify({"error": f"Error reading Imagen response: {e}"}), 500

    return jsonify({"image_base64": image_b64})


if __name__ == "__main__":
    # Runs on http://localhost:5050
    app.run(host="0.0.0.0", port=5050, debug=True)
