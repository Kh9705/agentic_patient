import fitz
from agent.pdf_extractor import process_page, is_good_ocr, render_page_as_image, tesseract_ocr

pdf_path = "patients/patient_1/admission_note.pdf"
doc = fitz.open(pdf_path)

print("Testing first 5 pages only...\n")
for i in range(5):
    result = process_page(doc[i], i)
    print(f"\nPAGE {i+1} | method={result['method']} | chars={len(result['text'])}")
    print(result['text'][:500])
    print("-"*50)

doc.close()