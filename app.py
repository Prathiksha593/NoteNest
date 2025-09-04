import os
from flask import Flask, request
import pytesseract
from PIL import Image
from transformers import pipeline
import nltk

# NLTK (some HF models rely on punkt)
nltk.download('punkt', quiet=True)

# Colab/Linux path for Tesseract
pytesseract.pytesseract.tesseract_cmd = r"/usr/bin/tesseract"

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Hugging Face summarizer (BART)
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def extract_text(image_path: str) -> str:
    img = Image.open(image_path)
    # You can add img = img.convert("L") to grayscale if OCR quality is low
    return pytesseract.image_to_string(img)

def summarize_text(text: str) -> str:
    text = " ".join(text.split())  # normalize whitespace
    if len(text.split()) < 30:
        return text

    # Chunk to avoid length limits
    max_chars = 1000
    chunks = [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

    partial_summaries = []
    for ch in chunks:
        s = summarizer(ch, max_length=120, min_length=40, do_sample=False)[0]['summary_text']
        partial_summaries.append(s)

    combined = " ".join(partial_summaries)
    if len(partial_summaries) > 1:
        final = summarizer(combined, max_length=150, min_length=60, do_sample=False)[0]['summary_text']
        return final
    return combined

@app.route("/", methods=["GET"])
def index():
    return """
    <!doctype html>
    <html>
    <head>
      <title>NoteNest — OCR + Summary</title>
      <link rel="preconnect" href="https://fonts.googleapis.com">
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
      <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap" rel="stylesheet">
      <style>
        body { font-family: Inter, system-ui, -apple-system, Arial; background:#f7fafc; margin:0; }
        .wrap { max-width: 880px; margin: 60px auto; background:#fff; padding:32px; border-radius:20px; box-shadow:0 10px 30px rgba(0,0,0,0.06); }
        h1 { margin:0 0 10px; font-weight:800; }
        .tag { color:#6b7280; margin-bottom:24px; }
        .card { border:1px solid #e5e7eb; border-radius:16px; padding:16px; background:#fafafa; }
        .btn { background:#2563eb; color:#fff; border:none; padding:12px 18px; border-radius:12px; cursor:pointer; font-weight:600; }
        .btn:hover { background:#1e40af; }
        input[type=file] { padding:10px; border:1px dashed #9ca3af; border-radius:12px; background:#f9fafb; width:100%; }
        pre { white-space:pre-wrap; word-wrap:break-word; background:#0b1020; color:#e5e7eb; padding:16px; border-radius:12px; }
        .grid { display:grid; grid-template-columns:1fr; gap:20px; }
        @media (min-width: 900px) { .grid { grid-template-columns:1fr 1fr; } }
      </style>
    </head>
    <body>
      <div class="wrap">
        <h1>📘 NoteNest</h1>
        <div class="tag">Upload a notes image → OCR → AI summary</div>
        <form action="/upload" method="post" enctype="multipart/form-data" class="card">
          <input type="file" name="file" accept=".png,.jpg,.jpeg,.bmp" required>
          <div style="margin-top:14px;">
            <button class="btn" type="submit">Upload & Summarize</button>
          </div>
        </form>
        <p style="color:#6b7280; margin-top:16px;">Tip: clear, well-lit images = better OCR.</p>
      </div>
    </body>
    </html>
    """

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return "No file uploaded", 400
    file = request.files["file"]
    if not file or file.filename == "":
        return "No file selected", 400

    save_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(save_path)

    extracted = extract_text(save_path)
    summary = summarize_text(extracted) if extracted.strip() else "No readable text found."

    return f"""
    <!doctype html>
    <html>
    <head>
      <title>NoteNest — Result</title>
      <link rel="preconnect" href="https://fonts.googleapis.com">
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
      <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap" rel="stylesheet">
      <style>
        body {{ font-family: Inter, system-ui, -apple-system, Arial; background:#f7fafc; margin:0; }}
        .wrap {{ max-width: 1100px; margin: 40px auto; background:#fff; padding:32px; border-radius:20px; box-shadow:0 10px 30px rgba(0,0,0,0.06); }}
        h1 {{ margin:0 0 12px; font-weight:800; }}
        .grid {{ display:grid; grid-template-columns:1fr; gap:20px; }}
        @media (min-width: 1000px) {{ .grid {{ grid-template-columns:1fr 1fr; }} }}
        .card {{ border:1px solid #e5e7eb; border-radius:16px; padding:16px; background:#fafafa; }}
        pre {{ white-space:pre-wrap; word-wrap:break-word; background:#0b1020; color:#e5e7eb; padding:16px; border-radius:12px; }}
        .btn {{ background:#2563eb; color:#fff; border:none; padding:12px 18px; border-radius:12px; cursor:pointer; font-weight:600; }}
        .btn:hover {{ background:#1e40af; }}
        a {{ text-decoration:none; }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <h1>📘 NoteNest — Results</h1>
        <div class="grid">
          <div class="card">
            <h3>📄 Extracted Notes</h3>
            <pre>{extracted}</pre>
          </div>
          <div class="card">
            <h3>✨ Summarized Notes</h3>
            <pre>{summary}</pre>
          </div>
        </div>
        <div style="margin-top:18px;">
          <a class="btn" href="/">← New upload</a>
        </div>
      </div>
    </body>
    </html>
    """

if __name__ == "__main__":
    # In Colab, we bind to 0.0.0.0:5000
    app.run(host="0.0.0.0", port=5000, debug=False)
