
import json
from pathlib import Path
from pypdf import PdfReader


# ==========================================
# 1. EXTRACT TEXT FROM ONE PDF
# ==========================================

def extract_text_from_pdf(pdf_path: Path) -> dict:

    reader = PdfReader(str(pdf_path))

    pages_data = []

    for page_number, page in enumerate(reader.pages, start=1):

        extracted_text = page.extract_text() or ""

        pages_data.append({
            "page_number": page_number,
            "text": extracted_text.strip()
        })

    return {
        "filename": pdf_path.name,
        "total_pages": len(reader.pages),
        "pages": pages_data
    }


# ==========================================
# 2. PROCESS ALL PDF FILES
# ==========================================

def process_all_pdfs(
    input_dir="pdf_documents",
    output_dir="extracted_text"
):

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # Check PDF folder
    if not input_path.exists():

        print(f"ERROR: Folder '{input_dir}' does not exist.")

        return {"total": 0, "success": 0, "failed": 0}

    # Create output folder
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all PDF files
    pdf_files = sorted(
        [
            file for file in input_path.iterdir()
            if file.is_file() and file.suffix.lower() == ".pdf"
        ]
    )

    expected_outputs = {f"{f.stem}.json" for f in pdf_files}
    for existing in output_path.glob("*.json"):
        if existing.name not in expected_outputs:
            existing.unlink()

    print("=" * 60)
    print("PDF TEXT EXTRACTION")
    print("=" * 60)

    print(f"PDF files found: {len(pdf_files)}")

    if not pdf_files:

        print("No PDF files found.")
        print(f"Place your PDFs inside: {input_path.resolve()}")

        return {"total": 0, "success": 0, "failed": 0}

    success_count = 0
    failed_count = 0

    for pdf_file in pdf_files:

        print(f"\nProcessing: {pdf_file.name}")

        try:

            # Extract PDF content
            extracted_doc = extract_text_from_pdf(pdf_file)

            # Count pages containing extracted text
            pages_with_text = sum(
                1 for page in extracted_doc["pages"]
                if page["text"].strip()
            )

            # Save JSON file
            output_json = output_path / f"{pdf_file.stem}.json"

            with open(output_json, "w", encoding="utf-8") as file:

                json.dump(
                    extracted_doc,
                    file,
                    indent=2,
                    ensure_ascii=False
                )

            print("Status: SUCCESS")
            print(f"Total pages: {extracted_doc['total_pages']}")
            print(f"Pages with text: {pages_with_text}")
            print(f"Saved to: {output_json}")

            if pages_with_text == 0:
                print(
                    "WARNING: No text extracted. "
                    "This PDF may contain scanned images."
                )

            success_count += 1

        except Exception as error:

            print(f"Status: FAILED")
            print(f"Error: {error}")

            failed_count += 1

    # ==========================================
    # 3. FINAL SUMMARY
    # ==========================================

    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)

    print(f"Total PDFs: {len(pdf_files)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {failed_count}")

    print("=" * 60)

    return {
        "total": len(pdf_files),
        "success": success_count,
        "failed": failed_count,
    }


# ==========================================
# 4. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    process_all_pdfs()
