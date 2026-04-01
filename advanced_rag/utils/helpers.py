"""
Shared utility functions for the Advanced RAG chatbot.
"""

import os
import base64
from typing import List

def get_all_files(directory: str, extensions: List[str]) -> List[str]:
    """
    Scans a directory for files with specific extensions.
    """
    file_paths = []
    for root, _, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in extensions):
                file_paths.append(os.path.join(root, file))
    return file_paths

def encode_image(image_path: str) -> str:
    """
    Encodes an image to a base64 string.
    """
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def cleanup_text(text: str) -> str:
    """
    Cleans up extracted text by removing excessive whitespace.
    """
    if not text:
        return ""
    return " ".join(text.split())
