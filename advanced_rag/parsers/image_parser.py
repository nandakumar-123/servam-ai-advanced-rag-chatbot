"""
Image extraction and OCR + Vision LLM processing for PDFs.
- Low-memory optimization: processes images one by one.
"""

import os
import base64
import pytesseract
import pdfplumber
from pdf2image import convert_from_path
# from groq import Groq (Making optional)
from dotenv import load_dotenv
from typing import List, Dict

class ImageParser:
    def __init__(self):
        load_dotenv()
        self.use_ocr = os.getenv("USE_OCR", "true").lower() == "true"
        self.use_vision = os.getenv("USE_VISION_LLM", "true").lower() == "true"
        self.tesseract_path = os.getenv("TESSERACT_PATH", r"C:/Program Files/Tesseract-OCR/tesseract.exe")
        self.vision_model = os.getenv("GROQ_VISION_MODEL", "llava-v1.5-7b")
        self.api_key = os.getenv("GROQ_API_KEY")
        
        # Configure Tesseract path for Windows
        if os.name == 'nt' and os.path.exists(self.tesseract_path):
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_path
        elif self.use_ocr:
            print(f"Warning: Tesseract not found at {self.tesseract_path}. OCR may fail.")

        self.client = None
        if self.use_vision and self.api_key:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.api_key)
            except (ImportError, Exception) as e:
                print(f"⚠️ Groq Vision client failed to load: {e}. Disabling vision fallback.")
                self.use_vision = False
        else:
            self.use_vision = False

    def extract_images_from_pdf(self, pdf_path: str) -> Dict[int, List[bytes]]:
        """
        Extracts images from a PDF and returns them mapped by page number.
        """
        page_images = {}
        try:
            # Low-memory: Convert images page by page
            # pdf2image.convert_from_path can be heavy on RAM for large PDFs
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    img_objs = page.images
                    if img_objs:
                        # If page has images, convert that specific page to image for processing
                        images = convert_from_path(
                            pdf_path, 
                            first_page=i+1, 
                            last_page=i+1,
                            fmt='jpeg',
                            grayscale=False
                        )
                        if images:
                            page_images[i+1] = images
        except Exception as e:
            print(f"Error extracting images from {pdf_path}: {e}")
        return page_images

    def process_image(self, image, page_number: int) -> str:
        """
        OCR first, then Vision LLM fallback.
        """
        result = ""
        ocr_text = ""
        
        # 1. OCR Method
        if self.use_ocr:
            try:
                ocr_text = pytesseract.image_to_string(image).strip()
                if ocr_text:
                    result += f"[OCR TEXT from page {page_number}]:\n{ocr_text}\n"
            except Exception as e:
                print(f"OCR failed for page {page_number}: {e}")

        # 2. Vision LLM Fallback (if OCR text is short or empty)
        if self.use_vision and (len(ocr_text) < 20 or not self.use_ocr):
            try:
                import io
                from PIL import Image
                
                # Convert PIL image to base64
                buffered = io.BytesIO()
                image.save(buffered, format="JPEG")
                img_str = base64.b64encode(buffered.getvalue()).decode()

                # Call Groq Vision API
                chat_completion = self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe all text, data, labels, and key information visible in this image in detail."},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{img_str}",
                                    },
                                },
                            ],
                        }
                    ],
                    model=self.vision_model,
                )
                description = chat_completion.choices[0].message.content
                result += f"[IMAGE DESCRIPTION from page {page_number}]:\n{description}"
            except Exception as e:
                print(f"Vision LLM failed for page {page_number}: {e}")
                
        return result
