# BassPheno pressure attachment update

Supports XLSX/XLS/XLSM, CSV/TSV/TXT, JSON, text-based PDF, scanned PDF (local OCR), and DOCX tables. Header names are matched case-insensitively; column order, point-row order, worksheet names, extra columns, title lines, and common Chinese/English force labels can vary. Explicit mN/kN/gf units are converted to N. UTF-8, UTF-16 and GB18030 text files are supported.

Data must still describe one fish: 25 identified sensing points and separately measured Global Fx/Fy/Fz. Missing channels, conflicting duplicates and ambiguous multiple time frames are rejected with an explanation. Global force is not guessed or calculated from point sums. SDK point numbers require a verified mapping. Sequential 1–25 indices are mapped to array indices 0–24 and require review.

Use the same filename stem for the fish photo and pressure document, e.g. fish01.jpg and fish01.pdf; letter case is ignored. JSON can instead supply a matching sample_id. There is no fixed worksheet name or fixed column position.

OCR and one-based index conversion show the extracted table in the existing conversation before fusion inference. Compare the extracted values, signs and decimals with the source, then type `confirm pressure` to proceed. If incorrect, upload a corrected document. The inference tool itself blocks unconfirmed OCR data, independently of the language model.

Source document, normalized CSV, import summary and model input arrays are saved with the upload. OCR runs locally; the document is not sent to the language-model API. Image-only classification and existing dataset analysis remain unchanged.

Install in the same interpreter used to run app.py:

    python -m pip install "pdfplumber>=0.11,<0.12" "Pillow<13" "xlrd>=2,<3" "rapidocr-onnxruntime>=1.4,<2"

Then restart app.py or start_share.py. The input accepts all supported formats through the same attachment button. This update does not change API credentials or trained weights.

Regression checks:

    python -m unittest test_pressure_io test_composer test_uploads -v

PDF/OCR fixture checks additionally use reportlab for test-only PDF generation:

    python -m unittest test_pressure_documents -v
