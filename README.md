# DocScan — Python Backend

FastAPI backend for document scanning with OpenCV edge detection, perspective correction, and Tesseract OCR.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| POST | `/scan` | Scan an image — detect, warp, OCR |
| POST | `/scan-pdf` | Scan all pages of a PDF |
| POST | `/ocr-only` | Run OCR on an image without detection |

### `/scan` response
```json
{
  "detected": true,
  "original": "<base64 jpg>",
  "outlined": "<base64 jpg with green outline>",
  "warped": "<base64 jpg perspective-corrected>",
  "ocr": {
    "text": "Hello World...",
    "word_count": 42,
    "confidence": 91.3
  },
  "metrics": {
    "image_width": 1280,
    "image_height": 720,
    "doc_width": 850,
    "doc_height": 1100,
    "coverage_pct": 80.5,
    "corners": [[x,y], ...]
  }
}
```

---

## Run locally

### Requirements
- Python 3.10+
- Tesseract installed on your system

**Install Tesseract:**
```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt install tesseract-ocr

# Windows
# Download installer from https://github.com/UB-Mannheim/tesseract/wiki
```

### Start the server
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Server runs at http://localhost:8000
Interactive API docs at http://localhost:8000/docs

### Test it
```bash
curl -X POST http://localhost:8000/scan \
  -F "file=@your_document.jpg"
```

---

## Deploy on Railway (free tier, easiest)

1. Push this folder to a GitHub repo
2. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub
3. Select your repo — Railway auto-detects the Dockerfile
4. Click **Deploy** — you get a live URL like `https://your-app.railway.app`

## Deploy on Render

1. Push to GitHub
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your repo, set:
   - **Runtime**: Docker
   - **Port**: 8000
4. Deploy

## Deploy with Docker anywhere

```bash
docker build -t docscan-api .
docker run -p 8000:8000 docscan-api
```

---

## Connect to the frontend

In the frontend `scanner.js`, add calls to this API for server-side processing:

```js
const formData = new FormData();
formData.append('file', imageBlob, 'scan.jpg');

const res = await fetch('https://your-api.railway.app/scan', {
  method: 'POST',
  body: formData,
});
const result = await res.json();
console.log(result.ocr.text);
```

---

## Add more languages for OCR

Install extra Tesseract language packs and pass `lang` to pytesseract:

```bash
# Ubuntu
sudo apt install tesseract-ocr-hin  # Hindi
sudo apt install tesseract-ocr-ara  # Arabic
```

```python
pytesseract.image_to_string(pil_img, lang='hin+eng')
```
