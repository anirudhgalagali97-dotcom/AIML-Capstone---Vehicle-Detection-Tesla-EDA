from pypdf import PdfReader
import sys

try:
    reader = PdfReader("1736858550_capstone1problemstatement.pdf")
    print(f"Number of pages: {len(reader.pages)}")
    full_text = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        full_text += f"--- Page {i+1} ---\n{text}\n"
    
    # Save to a file for easy reading
    with open("problem_statement.txt", "w", encoding="utf-8") as f:
        f.write(full_text)
    
    print("Successfully extracted text to problem_statement.txt")
    print(full_text[:500]) # Print first 500 chars to stdout
except Exception as e:
    print(f"Error reading PDF: {e}")
