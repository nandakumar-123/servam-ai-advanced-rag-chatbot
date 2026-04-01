"""
Table extraction logic for PDFs using pdfplumber.
- Optimized for 4GB RAM by avoiding heavy unstructured dependencies.
"""

import os
import pandas as pd
import pdfplumber
from typing import List
from dotenv import load_dotenv

class TableParser:
    def __init__(self):
        load_dotenv()
        # Strategy input is kept for compatibility but ignored for pdfplumber stability
        self.strategy = "pdfplumber" 

    def extract_tables(self, pdf_path: str, page_number: int) -> List[str]:
        """
        Extracts tables from a specific page using pdfplumber.
        """
        extracted_tables = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                if page_number <= len(pdf.pages):
                    page = pdf.pages[page_number - 1]
                    tables = page.extract_tables()
                    for i, table in enumerate(tables):
                        if table:
                            # Filter out None values in rows
                            clean_table = [[str(cell) if cell is not None else "" for cell in row] for row in table]
                            
                            # Use first row as header if it exists
                            if len(clean_table) > 1:
                                header = clean_table[0]
                                rows = clean_table[1:]
                                df = pd.DataFrame(rows, columns=header)
                            else:
                                df = pd.DataFrame(clean_table)
                                
                            # Convert to markdown for LLM readability
                            markdown_table = df.to_markdown(index=False)
                            extracted_tables.append(f"[TABLE {i+1} from page {page_number}]:\n{markdown_table}")

        except Exception as e:
            print(f"Error extracting tables from {pdf_path} (page {page_number}): {e}")
        
        return extracted_tables
