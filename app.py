"""
AI-Based Garbage Detection and Classification System
Flask Web Application
B.Tech AI Club Project
"""

import os
import json
import uuid
import datetime
import numpy as np
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file, session
from werkzeug.utils import secure_filename
from PIL import Image
import io

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
MODEL_PATH     = BASE_DIR / "models" / "garbage_cnn_model.h5"
UPLOAD_FOLDER  = BASE_DIR / "static" / "uploads"
HISTORY_FILE   = BASE_DIR / "static" / "prediction_history.json"
ALLOWED_EXTS   = {"png", "jpg", "jpeg", "webp", "bmp"}
IMG_SIZE       = (224, 224)
CLASSES        = ["Glass", "Metal", "Organic", "Paper", "Plastic"]
MAX_FILE_MB    = 10

CLASS_META = {
    "Glass":   {"icon": "🫙", "color": "#00BCD4", "tip": "Rinse and recycle. Separate by color if possible."},
    "Metal":   {"icon": "⚙️",  "color": "#9E9E9E", "tip": "Clean metal cans are 100% recyclable indefinitely."},
    "Organic": {"icon": "🌱", "color": "#4CAF50", "tip": "Compost organic waste to enrich soil naturally."},
    "Paper":   {"icon": "📄", "color": "#FF9800", "tip": "Flatten and keep dry before placing in recycling."},
    "Plastic": {"icon": "♻️", "color": "#2196F3", "tip": "Check the resin code (1–7) before recycling."},
}

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config["UPLOAD_FOLDER"]   = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_MB * 1024 * 1024

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────
model = None

def load_model():
    global model
    if MODEL_PATH.exists():
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(str(MODEL_PATH))
            print(f"[✓] Model loaded from {MODEL_PATH}")
        except Exception as e:
            print(f"[!] Model load error: {e}")
            model = None
    else:
        print("[!] Model file not found – running in demo mode.")

load_model()

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTS


def preprocess_image(img_path):
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError("Cannot read image file.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)


def predict(img_path):
    """Return (class_name, confidence, probabilities_dict)."""
    if model is None:
        # Demo mode – return random plausible prediction
        probs = np.random.dirichlet(np.ones(len(CLASSES)) * 0.5)
        idx   = int(np.argmax(probs))
        return CLASSES[idx], float(probs[idx]) * 100, {c: float(p) * 100 for c, p in zip(CLASSES, probs)}

    tensor = preprocess_image(img_path)
    preds  = model.predict(tensor, verbose=0)[0]
    idx    = int(np.argmax(preds))
    return CLASSES[idx], float(preds[idx]) * 100, {c: float(p) * 100 for c, p in zip(CLASSES, preds)}


def load_history():
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []


def save_history(entry):
    history = load_history()
    history.insert(0, entry)
    history = history[:50]   # keep latest 50
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    stats = {
        "total_predictions": len(load_history()),
        "model_status": "Online" if model else "Demo Mode",
        "classes": CLASSES,
    }
    return render_template("index.html", stats=stats, class_meta=CLASS_META)


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")

    # POST – handle file upload
    if "file" not in request.files:
        return render_template("error.html", error="No file part in the request.", code=400)

    file = request.files["file"]
    if file.filename == "":
        return render_template("error.html", error="No file selected. Please choose an image.", code=400)

    if not allowed_file(file.filename):
        return render_template("error.html",
                               error=f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTS).upper()}",
                               code=415)

    try:
        filename  = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
        save_path = UPLOAD_FOLDER / filename
        file.save(str(save_path))

        # Predict
        class_name, confidence, probs = predict(save_path)
        meta = CLASS_META.get(class_name, {})

        # Build result dict
        result = {
            "id":           uuid.uuid4().hex[:8],
            "timestamp":    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename":     filename,
            "class_name":   class_name,
            "confidence":   round(confidence, 2),
            "probabilities": {k: round(v, 2) for k, v in probs.items()},
            "icon":         meta.get("icon", "♻️"),
            "color":        meta.get("color", "#4CAF50"),
            "tip":          meta.get("tip", ""),
        }

        # Save to history
        history_entry = {
            "id":         result["id"],
            "timestamp":  result["timestamp"],
            "class_name": class_name,
            "confidence": result["confidence"],
            "filename":   filename,
        }
        save_history(history_entry)

        return render_template("result.html", result=result)

    except Exception as e:
        return render_template("error.html", error=f"Prediction failed: {str(e)}", code=500)


@app.route("/history")
def history():
    return render_template("history.html", history=load_history(), class_meta=CLASS_META)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint."""
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 415
    try:
        filename  = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
        save_path = UPLOAD_FOLDER / filename
        file.save(str(save_path))
        class_name, confidence, probs = predict(save_path)
        return jsonify({
            "class":       class_name,
            "confidence":  round(confidence, 2),
            "probabilities": {k: round(v, 2) for k, v in probs.items()},
            "timestamp":   datetime.datetime.now().isoformat(),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/download-report/<result_id>")
def download_report(result_id):
    """Generate a PDF report for a prediction result (via session or latest history)."""
    history = load_history()
    entry = next((h for h in history if h["id"] == result_id), None)
    if not entry:
        return render_template("error.html", error="Result not found.", code=404)

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=2*cm)
        styles = getSampleStyleSheet()
        story  = []

        title_style = ParagraphStyle("Title", parent=styles["Title"],
                                     fontSize=18, textColor=colors.HexColor("#1a1a2e"))
        story.append(Paragraph("Garbage Detection & Classification Report", title_style))
        story.append(Spacer(1, 0.4*cm))
        story.append(Paragraph(f"Report ID: {entry['id']}  |  {entry['timestamp']}", styles["Normal"]))
        story.append(Spacer(1, 0.6*cm))

        data = [
            ["Field", "Value"],
            ["Predicted Class", entry["class_name"]],
            ["Confidence", f"{entry['confidence']}%"],
            ["Timestamp", entry["timestamp"]],
        ]
        table = Table(data, colWidths=[6*cm, 10*cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1a1a2e")),
            ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
            ("FONTSIZE",   (0,0), (-1,-1), 11),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.whitesmoke, colors.white]),
            ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
            ("TOPPADDING", (0,0), (-1,-1), 8),
            ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ]))
        story.append(table)
        story.append(Spacer(1, 0.8*cm))
        story.append(Paragraph(
            "<b>About this result:</b> This prediction was generated by the AI-Based Garbage "
            "Classification CNN model trained on the TrashNet dataset.",
            styles["Normal"]
        ))

        doc.build(story)
        buf.seek(0)
        return send_file(
            buf,
            as_attachment=True,
            download_name=f"garbage_report_{result_id}.pdf",
            mimetype="application/pdf"
        )
    except ImportError:
        return render_template("error.html", error="reportlab not installed. Run: pip install reportlab", code=500)


@app.errorhandler(404)
def page_not_found(e):
    return render_template("error.html", error="Page not found.", code=404), 404

@app.errorhandler(413)
def too_large(e):
    return render_template("error.html",
                           error=f"File too large. Maximum size is {MAX_FILE_MB} MB.", code=413), 413

@app.errorhandler(500)
def server_error(e):
    return render_template("error.html", error="Internal server error.", code=500), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
