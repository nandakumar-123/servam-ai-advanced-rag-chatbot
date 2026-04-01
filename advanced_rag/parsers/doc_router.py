"""
Smart document router using pdfplumber and LlamaIndex native Document objects.
- Bypasses all LangChain dependencies for maximum stability on 4GB RAM.
"""

import os
import pdfplumber
from llama_index.core import Document
from .table_parser import TableParser
from .image_parser import ImageParser
from typing import List

class DocRouter:
    def __init__(self):
        self.table_parser = TableParser()
        self.image_parser = ImageParser()

    def process_pdf(self, pdf_path: str) -> List[Document]:
        """
        Processes a PDF using pdfplumber and returns LlamaIndex Document objects.
        """
        documents = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_number = i + 1
                    
                    # 1. Extract potential tables
                    tables = self.table_parser.extract_tables(pdf_path, page_number)
                    for table in tables:
                        documents.append(Document(
                            text=table,
                            metadata={
                                "source": os.path.basename(pdf_path),
                                "page_number": page_number,
                                "content_type": "table"
                            }
                        ))

                    # 2. Extract text (layout-aware)
                    text = page.extract_text(layout=True)
                    if text:
                        documents.append(Document(
                            text=text,
                            metadata={
                                "source": os.path.basename(pdf_path),
                                "page_number": page_number,
                                "content_type": "text"
                            }
                        ))

        except Exception as e:
            print(f"Error processing {pdf_path}: {e}")
        
        return documents
