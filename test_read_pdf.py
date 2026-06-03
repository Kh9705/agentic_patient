import fitz
import pytesseract
from PIL import Image
import io

def ocr_pdf_page(pdf_path, page_num=0):
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    
    # render page as image at 300 DPI (good quality for OCR)
    mat = fitz.Matrix(300/72, 300/72)
    clip = page.get_pixmap(matrix=mat)
    
    # convert to PIL image
    img_bytes = clip.tobytes("png")
    img = Image.open(io.BytesIO(img_bytes))
    
    # run OCR
    text = pytesseract.image_to_string(img)
    return text

pdf_path = "patients/patient_1/admission_note.pdf"

# test first 3 pages
for i in range(3):
    print(f"\n{'='*60}")
    print(f"PAGE {i+1}")
    print('='*60)
    text = ocr_pdf_page(pdf_path, page_num=i)
    print(text[:2000])