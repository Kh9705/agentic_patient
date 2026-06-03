import fitz
import pytesseract
from PIL import Image
import io
import os
import base64
import time
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ──────────────────────────────────────────────
# CONSTANTS
OCR_DPI = 300        # for tesseract
VISION_DPI = 150     # lower res for Groq vision (pixel limit)
MIN_TEXT_LENGTH = 100        # below this → treat page as handwritten
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
TEXT_MODEL = "llama-3.1-8b-instant"
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds


# ──────────────────────────────────────────────
# STEP 1: Render a PDF page as a PIL image
# ──────────────────────────────────────────────
def render_page_as_image(page) -> Image.Image:
    """Renders a PDF page at 300 DPI and returns a PIL Image."""
    mat = fitz.Matrix(OCR_DPI / 72, OCR_DPI / 72)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    return Image.open(io.BytesIO(img_bytes))


# ──────────────────────────────────────────────
# STEP 2: Try tesseract OCR on a page image
# ──────────────────────────────────────────────
def tesseract_ocr(image: Image.Image) -> str:
    """Runs Tesseract OCR on a PIL image. Returns extracted text."""
    try:
        return pytesseract.image_to_string(image).strip()
    except Exception as e:
        return ""


# ──────────────────────────────────────────────
# STEP 3: Use Groq vision for handwritten pages
# ──────────────────────────────────────────────
def vision_extract(page, page_num: int) -> str:
    """
    Sends a page to llama-4-scout vision model at lower DPI.
    Groq max is 33.1M pixels — 150 DPI keeps us well under that.
    """
    # re-render at lower DPI specifically for vision
    mat = fitz.Matrix(VISION_DPI / 72, VISION_DPI / 72)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    b64_image = base64.b64encode(img_bytes).decode("utf-8")

    prompt = """This is a page from a clinical medical record.
Extract ALL readable information including:
- Patient vitals (pulse, BP, temperature, SpO2, RR, glucose, GCS)
- Diagnoses mentioned
- Procedures performed
- Medications listed
- Lab values
- Dates and times
- Any clinical notes

Format your response as:
EXTRACTED FROM PAGE (handwritten/form):
[list everything you can read]

If something is illegible write: [ILLEGIBLE]
Do NOT guess or invent values you cannot clearly read."""

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64_image}"
                                }
                            },
                            {
                                "type": "text",
                                "text": prompt
                            }
                        ]
                    }
                ],
                max_tokens=1000
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"    [vision retry {attempt+1}/{MAX_RETRIES}] Error: {e}")
                time.sleep(RETRY_DELAY)
            else:
                return f"[VISION_EXTRACTION_FAILED: {str(e)}]"

# ──────────────────────────────────────────────
# STEP 4: Process a single page intelligently
# ──────────────────────────────────────────────
CLINICAL_KEYWORDS = [
    "diagnosis", "patient", "medication", "vital", "pulse", 
    "bp", "glucose", "temp", "procedure", "iv", "injection",
    "lab", "report", "blood", "urine", "chart", "doctor",
    "admission", "discharge", "dose", "tablet", "capsule"
]

def is_good_ocr(text: str) -> bool:
    """Good quality typed text — use directly."""
    if len(text) < 100:
        return False
    words = text.split()
    if len(words) < 20:
        return False
    real_words = [w for w in words if w.isalpha() and len(w) > 2]
    quality_ratio = len(real_words) / len(words)
    return quality_ratio > 0.55


def has_clinical_content(text: str) -> bool:
    """
    Checks if a garbled page at least contains clinical keywords.
    If yes → worth sending to vision.
    If no  → empty form, skip it.
    """
    text_lower = text.lower()
    matches = [kw for kw in CLINICAL_KEYWORDS if kw in text_lower]
    return len(matches) >= 2  # at least 2 clinical keywords


def process_page(page, page_num: int) -> dict:
    """
    Three-tier page processor:
    1. Good OCR  → use tesseract text
    2. Poor OCR + clinical keywords → send to vision
    3. Poor OCR + no clinical keywords → skip (empty form)
    """
    image = render_page_as_image(page)
    ocr_text = tesseract_ocr(image)

    # tier 1 — good typed text
    if is_good_ocr(ocr_text):
        return {
            "page": page_num + 1,
            "method": "tesseract",
            "confidence": "high",
            "text": ocr_text
        }

    # tier 2 — garbled but has clinical content → vision
    elif has_clinical_content(ocr_text):
        print(f"  Page {page_num+1}: garbled but has clinical keywords → vision model")
        vision_text = vision_extract(page, page_num)
        return {
            "page": page_num + 1,
            "method": "vision",
            "confidence": "medium",
            "text": vision_text,
            "note": "Handwritten/form page — extracted via vision, verify carefully"
        }

    # tier 3 — empty form, nothing useful
    else:
        print(f"  Page {page_num+1}: no clinical content → skipping")
        return {
            "page": page_num + 1,
            "method": "skipped",
            "confidence": "none",
            "text": "",
            "note": "Empty or non-clinical form page — skipped"
        }
# ──────────────────────────────────────────────
# STEP 5: Extract all pages from a PDF
# ──────────────────────────────────────────────
def extract_pdf(pdf_path: str) -> dict:
    """
    Main function. Reads every page of a PDF.
    Returns structured dict with all extracted text + metadata.
    """
    if not os.path.exists(pdf_path):
        return {"status": "error", "message": f"PDF not found: {pdf_path}"}

    print(f"\nExtracting: {pdf_path}")

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        return {"status": "error", "message": f"Cannot open PDF: {str(e)}"}

    total_pages = len(doc)
    print(f"Total pages: {total_pages}")

    pages = []
    tesseract_count = 0
    vision_count = 0

    for i in range(total_pages):
        print(f"  Processing page {i+1}/{total_pages}...", end=" ")
        result = process_page(doc[i], i)
        pages.append(result)

        if result["method"] == "tesseract":
            tesseract_count += 1
            print("✓ tesseract")
        else:
            vision_count += 1
            print("✓ vision")

    doc.close()

    # combine all text into one string for the agent
    full_text = "\n\n".join([
        f"=== PAGE {p['page']} ({p['method'].upper()}) ===\n{p['text']}"
        for p in pages
    ])

    return {
        "status": "ok",
        "pdf_path": pdf_path,
        "total_pages": total_pages,
        "tesseract_pages": tesseract_count,
        "vision_pages": vision_count,
        "pages": pages,
        "full_text": full_text
    }