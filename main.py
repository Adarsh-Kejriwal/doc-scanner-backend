from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import pytesseract
import fitz  # PyMuPDF
import base64
import io
from PIL import Image

app = FastAPI(title="DocScan API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict to your frontend domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Helpers ────────────────────────────────────────────────────────────────

def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order corners: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left  (smallest sum)
    rect[2] = pts[np.argmax(s)]   # bottom-right (largest sum)
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    return rect


def detect_document(image: np.ndarray):
    """
    Detect the largest quadrilateral (document) in the image.
    Returns ordered corner points or None if not found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # Dilate edges to close small gaps
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    min_area = image.shape[0] * image.shape[1] * 0.05

    for cnt in contours[:10]:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            return order_corners(approx.reshape(4, 2))

    return None


def perspective_warp(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Apply perspective transform to get a flat top-down scan."""
    tl, tr, br, bl = corners

    width_top = np.linalg.norm(tr - tl)
    width_bot = np.linalg.norm(br - bl)
    width = int(max(width_top, width_bot))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    height = int(max(height_left, height_right))

    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(image, M, (width, height))
    return warped


def draw_outline(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Draw green outline + corner dots on a copy of the image."""
    out = image.copy()
    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(out, [pts], isClosed=True, color=(29, 158, 117), thickness=3)
    for pt in corners:
        cv2.circle(out, tuple(pt.astype(int)), 8, (29, 158, 117), -1)
        cv2.circle(out, tuple(pt.astype(int)), 8, (255, 255, 255), 2)
    return out


def image_to_base64(image: np.ndarray, fmt: str = ".jpg") -> str:
    """Encode a cv2 image to base64 string."""
    _, buf = cv2.imencode(fmt, image)
    return base64.b64encode(buf).decode("utf-8")


def decode_upload(data: bytes) -> np.ndarray:
    """Decode uploaded bytes to a cv2 BGR image."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")
    return img


def run_ocr(image: np.ndarray) -> dict:
    """Run Tesseract OCR and return text + confidence."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    data = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT)
    words = [w for w in data["text"] if w.strip()]
    confs = [c for c, w in zip(data["conf"], data["text"]) if w.strip() and c != -1]
    avg_conf = round(sum(confs) / len(confs), 1) if confs else 0
    full_text = pytesseract.image_to_string(pil_img).strip()
    return {"text": full_text, "word_count": len(words), "confidence": avg_conf}


# ─── Routes ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "message": "DocScan API is running"}


@app.post("/scan")
async def scan_document(file: UploadFile = File(...)):
    """
    Scan an uploaded image:
    - Detects the document outline
    - Applies perspective correction
    - Runs OCR
    Returns outlined image, warped scan, and extracted text — all base64.
    """
    data = await file.read()
    image = decode_upload(data)
    h, w = image.shape[:2]

    corners = detect_document(image)

    if corners is None:
        return JSONResponse({
            "detected": False,
            "message": "No document detected. Try better lighting or contrast.",
            "original": image_to_base64(image),
            "outlined": None,
            "warped": None,
            "ocr": None,
            "metrics": {"width": w, "height": h},
        })

    outlined = draw_outline(image, corners)
    warped = perspective_warp(image, corners)
    ocr_result = run_ocr(warped)

    doc_w = int(max(
        np.linalg.norm(corners[1] - corners[0]),
        np.linalg.norm(corners[2] - corners[3])
    ))
    doc_h = int(max(
        np.linalg.norm(corners[3] - corners[0]),
        np.linalg.norm(corners[2] - corners[1])
    ))
    coverage = round((doc_w * doc_h) / (w * h) * 100, 1)

    return JSONResponse({
        "detected": True,
        "original": image_to_base64(image),
        "outlined": image_to_base64(outlined),
        "warped": image_to_base64(warped),
        "ocr": ocr_result,
        "metrics": {
            "image_width": w,
            "image_height": h,
            "doc_width": doc_w,
            "doc_height": doc_h,
            "coverage_pct": coverage,
            "corners": corners.tolist(),
        },
    })


@app.post("/scan-pdf")
async def scan_pdf(file: UploadFile = File(...)):
    """
    Scan a PDF: renders each page as an image, detects document, runs OCR.
    Returns results for each page.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")

    data = await file.read()
    pdf = fitz.open(stream=data, filetype="pdf")
    pages = []

    for i, page in enumerate(pdf):
        mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better OCR
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = decode_upload(img_data)

        corners = detect_document(image)
        if corners is not None:
            warped = perspective_warp(image, corners)
            outlined = draw_outline(image, corners)
            ocr = run_ocr(warped)
            pages.append({
                "page": i + 1,
                "detected": True,
                "outlined": image_to_base64(outlined),
                "warped": image_to_base64(warped),
                "ocr": ocr,
            })
        else:
            ocr = run_ocr(image)
            pages.append({
                "page": i + 1,
                "detected": False,
                "outlined": image_to_base64(image),
                "warped": None,
                "ocr": ocr,
            })

    pdf.close()
    return JSONResponse({"total_pages": len(pages), "pages": pages})


@app.post("/ocr-only")
async def ocr_only(file: UploadFile = File(...)):
    """Run OCR on an image without document detection."""
    data = await file.read()
    image = decode_upload(data)
    result = run_ocr(image)
    return JSONResponse(result)
