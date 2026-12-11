from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import csv
import hashlib
import io
import json
import math
import re
import statistics
import unicodedata

PRESSURE_EXTENSIONS = (".xlsx", ".xls", ".xlsm", ".csv", ".tsv", ".txt", ".json", ".pdf", ".docx")
MAX_BYTES = 12 * 1024 * 1024
MAX_ROWS, MAX_COLS = 2000, 256


def norm(value):
    s = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", s)


INDEX_NAMES = {
    norm(x)
    for x in (
        "Array index",
        "Point index",
        "Point ID",
        "Point",
        "Index",
        "ID",
        "Sensor index",
        "\u6d4b\u70b9\u7f16\u53f7",
        "\u6d4b\u70b9",
        "\u70b9\u53f7",
        "\u70b9\u7f16\u53f7",
        "\u7f16\u53f7",
        "\u5e8f\u53f7",
        "\u6570\u7ec4\u7d22\u5f15",
        "\u7d22\u5f15",
    )
}
GLOBAL_NAMES = {
    norm(x)
    for x in (
        "Global",
        "Overall",
        "Total",
        "Global force",
        "Global forces",
        "Overall force",
        "\u6574\u4f53",
        "\u6574\u4f53\u529b",
        "\u5168\u5c40",
        "\u5168\u5c40\u529b",
        "\u603b\u529b",
        "\u603b\u8ba1",
        "\u5408\u8ba1",
    )
}
UNITS = {
    "n": 1.0,
    "mn": 0.001,
    "kn": 1000.0,
    "gf": 0.00980665,
    "kgf": 9.80665,
    "\u725b": 1.0,
    "\u725b\u987f": 1.0,
}
UNIT_PATTERN = "(?:kgf|gf|mN|kN|N|\u725b\u987f|\u725b)"


def unit_in(value):
    s = unicodedata.normalize("NFKC", str(value or "")).strip()
    if re.search("(?i)(?:kpa|mpa|\\bpa\\b)|\u5e15", s):
        raise ValueError(
            "Pressure in Pa/kPa cannot be converted to force in N without a contact area. Supply measured force components."
        )
    m = re.search(r"[\[(]\s*(" + UNIT_PATTERN + r")\s*[\])]", s, re.I)
    if not m:
        m = re.search("(?:\u5355\u4f4d|unit)\\s*[:=\uff1a]?\\s*(" + UNIT_PATTERN + r")\b", s, re.I)
    if not m:
        m = re.search(r"[_/\s]+(" + UNIT_PATTERN + r")\s*$", s, re.I)
    return UNITS[m.group(1).casefold()] if m else None


def field_name(value):
    s = unicodedata.normalize("NFKC", str(value or "")).strip()
    s = re.sub(r"[\[(][^\])]*[\])]", "", s)
    s = re.sub(r"(?i)[_/\s]+(?:kgf|gf|mn|kn|n|kpa|mpa|pa)$", "", s)
    key = norm(s)
    if key in INDEX_NAMES:
        return "index"
    for axis in "xyz":
        if key in {
            axis,
            "f" + axis,
            "force" + axis,
            axis + "force",
            axis + "axisforce",
            axis + "\u8f74\u529b",
            axis + "\u65b9\u5411\u529b",
            axis + "\u5411\u529b",
            "\u529b" + axis,
            axis + "\u5206\u529b",
        }:
            return "f" + axis
    return None


def number(value, scale=1.0):
    if isinstance(value, bool) or value is None:
        raise ValueError("Missing or non-numeric force value; values cannot be guessed.")
    if isinstance(value, (int, float)):
        v = float(value)
    else:
        s = unicodedata.normalize("NFKC", str(value)).strip().replace("−", "-").replace("﹣", "-")
        if s.startswith("="):
            raise ValueError("Excel formula cells must be replaced by measured numeric values.")
        m = re.fullmatch(
            r"([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(" + UNIT_PATTERN + r")?",
            s,
            re.I,
        )
        if not m:
            raise ValueError(f"Unrecognized numeric force cell: {s[:40]!r}.")
        if m.group(2):
            scale = UNITS[m.group(2).casefold()]
        v = float(m.group(1).replace(",", "."))
    v *= scale
    if not math.isfinite(v) or abs(v) > 3.4028234e38:
        raise ValueError("All force values must be finite and within the float32 range.")
    return v


def point_index(value):
    key = norm(re.sub(r"[\[(][^\])]*[\])]", "", str(value)))
    if key in GLOBAL_NAMES:
        return "global"
    if isinstance(value, bool):
        raise ValueError("Invalid point index.")
    s = str(value).strip()
    m = re.fullmatch("(?i)(?:p|point\\s*|\u6d4b\u70b9\\s*|\u70b9\\s*)?(\\d{1,2})(?:\\.0+)?", s)
    if not m:
        raise ValueError(
            "Point rows need explicit indices 0–24 (or sequential 1–25), plus a Global row."
        )
    return int(m.group(1))


@dataclass
class Table:
    source: str
    rows: list
    ocr: bool = False


@dataclass
class Extraction:
    data: dict
    sources: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    used_ocr: bool = False

    def summary(self):
        return {
            "sources": self.sources,
            "notes": self.notes,
            "used_ocr": self.used_ocr,
            "point_count": 25,
            "force_unit": "N",
            "review_required": self.used_ocr or any("one-based" in s for s in self.notes),
            "columns": ["Array index", "Fx (N)", "Fy (N)", "Fz (N)"],
        }


def parse_tables(tables):
    """Map by header meaning, sort explicit point indices, reject ambiguous samples."""
    points, global_values, sources, scales_seen, notes = {}, [], [], set(), []
    used_ocr = False

    def put(idx, values):
        if idx == "global":
            if values not in global_values:
                global_values.append(values)
            return
        if idx in points and points[idx] != values:
            raise ValueError(
                f"Conflicting duplicate point {idx}. The document may contain multiple samples or time frames; upload one summarized sample."
            )
        points[idx] = values

    for table in tables:
        if len(table.rows) > MAX_ROWS or any(len(row) > MAX_COLS for row in table.rows):
            raise ValueError("A pressure table may contain at most 2000 rows and 256 columns.")
        mapped = None
        table_used = False
        context = " ".join(str(c or "") for row in table.rows[:8] for c in row)
        default_unit = unit_in(context) or 1.0
        for row in table.rows:
            if not row or not any(v is not None and str(v).strip() for v in row):
                continue
            mapping = {}
            for j, cell in enumerate(row):
                key = field_name(cell)
                if key:
                    if key in mapping:
                        raise ValueError(
                            f"Duplicate {key} columns in {table.source}; remove the ambiguity."
                        )
                    mapping[key] = j
            if all(k in mapping for k in ("fx", "fy", "fz")):
                if "index" in mapping:
                    if any("sdk" in str(x).casefold() for x in row):
                        raise ValueError(
                            "SDK point IDs require a verified mapping to the model array indices."
                        )
                    mapped = (
                        mapping,
                        [unit_in(row[mapping[k]]) or default_unit for k in ("fx", "fy", "fz")],
                    )
                    continue

                if any(
                    g in norm(table.source + " " + context)
                    for g in ("global", "overall", "\u5168\u5c40", "\u6574\u4f53")
                ):
                    mapped = (
                        mapping,
                        [unit_in(row[mapping[k]]) or default_unit for k in ("fx", "fy", "fz")],
                    )
                    continue
            if mapped is None:
                continue
            mapping, units = mapped
            if len(row) <= max(mapping.values()):
                raise ValueError(f"Incomplete force row in {table.source}.")
            idx_value = row[mapping["index"]] if "index" in mapping else "Global"
            if not str(idx_value or "").strip() and idx_value != 0:
                continue
            try:
                idx = point_index(idx_value)
            except ValueError:
                if not any(
                    re.search(r"\d", str(row[mapping[k]] or "")) for k in ("fx", "fy", "fz")
                ):
                    continue
                raise
            vals = [number(row[mapping[k]], u) for k, u in zip(("fx", "fy", "fz"), units)]
            put(idx, vals)
            scales_seen.update(units)
            table_used = True
        if table_used:
            sources.append(table.source)
            used_ocr |= table.ocr
    if not points:
        return parse_wide(tables)
    ids = set(points)
    if ids == set(range(1, 26)):
        points = {i - 1: v for i, v in points.items()}
        notes.append(
            "Sequential one-based point indices 1–25 were mapped to model array indices 0–24. These are not verified SDK point IDs."
        )
    elif ids != set(range(25)):
        missing = sorted(set(range(25)) - ids)
        raise ValueError(
            f"Expected exactly 25 explicit point indices. Missing 0-based indices: {missing}; found: {sorted(ids)}."
        )
    if len(global_values) != 1:
        raise ValueError(
            "Supply one separately measured Global/Overall Fx, Fy and Fz row. Global force is not inferred by summing point forces."
            if not global_values
            else "Conflicting Global force rows; upload data for one sample only."
        )
    if scales_seen != {1.0}:
        notes.append("Explicit force units were converted to newtons.")
    return Extraction(
        {"point_forces_N": [points[i] for i in range(25)], "global_force_N": global_values[0]},
        list(dict.fromkeys(sources)),
        notes,
        used_ocr,
    )


def parse_wide(tables):
    candidates = []
    for table in tables:
        for pos, row in enumerate(table.rows[:40]):
            fields = {}
            for j, cell in enumerate(row):
                key = norm(re.sub(r"[\[(][^\])]*[\])]", "", str(cell or "")))
                m = re.fullmatch("(?:p|point|sensor|\u6d4b\u70b9|\u70b9)?(\\d{1,2})(f?[xyz])", key)
                rev = re.fullmatch("(f?[xyz])(?:p|point|\u6d4b\u70b9)?(\\d{1,2})", key)
                if m:
                    target = (int(m[1]), m[2][-1])
                elif rev:
                    target = (int(rev[2]), rev[1][-1])
                else:
                    gm = re.fullmatch(
                        "(?:global|overall|total|\u6574\u4f53|\u5168\u5c40)(?:force)?f?([xyz])", key
                    )
                    if gm:
                        target = ("global", gm[1])
                    else:
                        continue
                if target in fields:
                    raise ValueError(f"Duplicate wide force column: {cell}.")
                fields[target] = (j, unit_in(cell) or 1.0)
            ids = {idx for idx, a in fields if idx != "global"}
            if ids not in (set(range(25)), set(range(1, 26))):
                continue
            expected = {(idx, a) for idx in ids | {"global"} for a in "xyz"}
            if set(fields) != expected:
                continue
            values = []
            for data in table.rows[pos + 1 :]:
                if not any(str(c or "").strip() for c in data):
                    continue
                if len(data) <= max(j for j, u in fields.values()):
                    raise ValueError("Incomplete wide-format force row.")
                item = {k: number(data[j], u) for k, (j, u) in fields.items()}
                if item not in values:
                    values.append(item)
            if len(values) != 1:
                raise ValueError(
                    "The wide export contains multiple time frames or samples. Export one stable-window summary; no time interval or averaging rule is guessed."
                )
            v = values[0]
            ordered = sorted(ids)
            notes = ["Recognized explicit wide-format force columns."]
            if ids == set(range(1, 26)):
                notes.append(
                    "Sequential one-based point indices were mapped to model array indices; verify the order."
                )
            candidates.append(
                Extraction(
                    {
                        "point_forces_N": [[v[(i, a)] for a in "xyz"] for i in ordered],
                        "global_force_N": [v[("global", a)] for a in "xyz"],
                    },
                    [table.source],
                    notes,
                    table.ocr,
                )
            )
    if not candidates:
        raise ValueError(
            "Could not identify a pressure table. Include a point-index column and Fx/Fy/Fz columns (any order/case), 25 points and a separately measured Global row."
        )
    if any(c.data != candidates[0].data for c in candidates[1:]):
        raise ValueError("More than one different pressure sample was found in this document.")
    return candidates[0]


def text_tables(text, source, ocr=False):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    out = []
    for delim in (",", ";", "\t", "|"):
        if any(delim in s for s in lines):
            try:
                rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim, strict=True))
                out.append(Table(source, rows, ocr))
            except csv.Error:
                pass
    rows = []
    for line in lines:
        cells = re.split(r"\s{2,}", line)
        if len(cells) < 4:
            # Keep multi-word header names together in whitespace-delimited TXT/PDF.
            header = re.findall(
                "(?:Array\\s*index|Point\\s*(?:index|id)|\u6d4b\u70b9\u7f16\u53f7|\u6570\u7ec4\u7d22\u5f15|\u7f16\u53f7|\u5e8f\u53f7|Index|Point|ID|F\\s*[_ ]?\\s*[xyz])(?:\\s*[\\[(]\\s*"
                + UNIT_PATTERN
                + r"\s*[\])])?",
                line,
                re.I,
            )
            cells = (
                header
                if sum(field_name(x) in ("fx", "fy", "fz") for x in header) == 3
                else re.split(r"\s+", line)
            )
        rows.append(cells)
    out.append(Table(source, rows, ocr))
    return out


def _read_text(path):
    b = path.read_bytes()
    if b.startswith((b"\xff\xfe", b"\xfe\xff")):
        return b.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return b.decode(encoding)
        except UnicodeError:
            pass
    raise ValueError("Text encoding could not be recognized. Save as UTF-8, UTF-16, or GB18030.")


def _check_zip(path):
    try:
        with ZipFile(path) as z:
            if sum(x.file_size for x in z.infolist()) > 40 * 1024 * 1024:
                raise ValueError("The uncompressed document must be no larger than 40 MB.")
    except BadZipFile:
        raise ValueError("This is not a valid Office document.") from None


def _excel_tables(path):
    if path.suffix.lower() == ".xls":
        try:
            import xlrd
        except ImportError:
            raise ValueError("Install xlrd to read .xls files.") from None
        with xlrd.open_workbook(str(path), on_demand=True) as book:
            if any(s.nrows > MAX_ROWS or s.ncols > MAX_COLS for s in book.sheets()):
                raise ValueError("A pressure sheet may contain at most 2000 rows and 256 columns.")
            return [Table(s.name, [s.row_values(i) for i in range(s.nrows)]) for s in book.sheets()]
    _check_zip(path)
    try:
        from openpyxl import load_workbook

        with path.open("rb") as stream:
            book = load_workbook(stream, read_only=True, data_only=False, keep_links=False)
            try:
                if len(book.sheetnames) > 30:
                    raise ValueError("Use a workbook with at most 30 worksheets.")
                if any((s.max_row or 1) > MAX_ROWS or (s.max_column or 1) > MAX_COLS for s in book):
                    raise ValueError(
                        "A pressure sheet may contain at most 2000 rows and 256 columns."
                    )
                return [
                    Table(
                        s.title,
                        list(
                            s.iter_rows(
                                max_row=min(s.max_row or 1, MAX_ROWS),
                                max_col=min(s.max_column or 1, MAX_COLS),
                                values_only=True,
                            )
                        ),
                    )
                    for s in book
                ]
            finally:
                book.close()
    except ImportError:
        raise ValueError("Install openpyxl and defusedxml to read Excel files.") from None


def _docx_tables(path):
    _check_zip(path)
    from defusedxml.ElementTree import fromstring

    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(path) as z:
        r = fromstring(z.read("word/document.xml"))
    result = []
    for i, t in enumerate(r.findall(".//w:tbl", ns)):
        rows = []
        for tr in t.findall("w:tr", ns):
            rows.append(
                [
                    " ".join(x.text or "" for x in c.findall(".//w:t", ns))
                    for c in tr.findall("w:tc", ns)
                ]
            )
        result.append(Table(f"Word table {i + 1}", rows))
    return result


@lru_cache(maxsize=1)
def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        raise ValueError(
            "Scanned PDFs require rapidocr-onnxruntime. Install the updated requirements first."
        ) from None
    return RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)


def _ocr_rows(image):
    import numpy as np

    result, _ = _ocr_engine()(np.array(image.convert("RGB")))
    if not result:
        return [], ""
    heights = [max(b[1] for b in box) - min(b[1] for b in box) for box, s, score in result]
    tolerance = max(5, statistics.median(heights) * 0.55)
    records = sorted(result, key=lambda v: sum(p[1] for p in v[0]) / 4)
    groups = []
    for box, s, score in records:
        y = sum(p[1] for p in box) / 4
        x = sum(p[0] for p in box) / 4
        if not groups or abs(y - groups[-1][0]) > tolerance:
            groups.append([y, []])
        if re.fullmatch(r"(?i)(?:p\d+|[+−-]?[\d.,]+(?:e[+−-]?\d+)?)", s.strip()) and score < 0.90:
            raise ValueError(
                "OCR confidence is too low for a numeric cell. Upload a clearer scan or a text/Excel export; values were not guessed."
            )
        groups[-1][1].append((x, s))
    rows = [[s for x, s in sorted(g[1])] for g in groups]
    return rows, "\n".join("  ".join(row) for row in rows)


def _pdf_extract(path):
    try:
        import pdfplumber
    except ImportError:
        raise ValueError(
            "PDF support requires pdfplumber. Install the updated requirements."
        ) from None
    tables = []
    texts = []
    scans = []
    try:
        with pdfplumber.open(path) as book:
            if len(book.pages) > 10:
                raise ValueError("Upload a pressure PDF with at most 10 pages.")
            for i, p in enumerate(book.pages):
                text = p.extract_text() or ""
                texts.append((i, text))
                if len(text.strip()) < 20:
                    scans.append(i)
                    continue
                for j, t in enumerate(p.extract_tables() or []):
                    tables.append(Table(f"PDF page {i + 1}, table {j + 1}", t))
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(
            "The PDF could not be read. Use an unencrypted, readable pressure document."
        ) from e
    # Try table extraction and text extraction independently before merging pages.
    options = [tables]
    text_options = [text_tables(t, f"PDF page {i + 1}") for i, t in texts if t.strip()]
    if text_options:
        for delim_index in range(max(map(len, text_options))):
            options.append([ts[min(delim_index, len(ts) - 1)] for ts in text_options])
    for option in options:
        try:
            return parse_tables(option)
        except ValueError:
            pass

    import pypdfium2 as pdfium

    ocr_tables = []
    with pdfium.PdfDocument(str(path)) as book:
        for i in range(len(book)):
            page = book[i]
            try:
                scale = min(2.5, 2400 / max(page.get_width(), page.get_height()))
                bitmap = page.render(scale=scale)
                try:
                    rows, text = _ocr_rows(bitmap.to_pil())
                finally:
                    bitmap.close()
                ocr_tables.append(Table(f"PDF page {i + 1} (OCR)", rows, True))
            finally:
                page.close()
    try:
        return parse_tables(ocr_tables)
    except ValueError:
        reconstructed = []
        for table in ocr_tables:
            reconstructed.append(
                text_tables("\n".join("  ".join(row) for row in table.rows), table.source, True)[-1]
            )
        return parse_tables(reconstructed)


def load_pressure_document(path):
    path = Path(path)
    if path.suffix.lower() not in PRESSURE_EXTENSIONS:
        raise ValueError("Unsupported pressure document type.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("The pressure document must be no larger than 12 MB.")
    ext = path.suffix.lower()
    if ext == ".json":
        try:
            data = json.loads(_read_text(path))
        except (ValueError, UnicodeError):
            raise ValueError("The pressure JSON is not valid.") from None
        if not isinstance(data, dict):
            raise ValueError("The pressure JSON must be an object.")
        aliases = {}
        for k, v in data.items():
            if norm(k) in aliases:
                raise ValueError(
                    "Duplicate JSON field aliases; keep one unambiguous value per field."
                )
            aliases[norm(k)] = v
        canonical = {}
        for key in (
            "sample_id",
            "point_forces_N",
            "global_force_N",
            "feature_schema",
            "point_features",
            "global_features",
        ):
            if norm(key) in aliases:
                canonical[key] = aliases[norm(key)]
        return Extraction(canonical, ["JSON"], [], False)
    if ext in (".xlsx", ".xls", ".xlsm"):
        return parse_tables(_excel_tables(path))
    if ext == ".docx":
        return parse_tables(_docx_tables(path))
    if ext == ".pdf":
        return _pdf_extract(path)
    options = text_tables(_read_text(path), path.name)
    errors = []
    for table in options:
        try:
            return parse_tables([table])
        except ValueError as e:
            errors.append(str(e))
    detailed = next((x for x in errors if not x.startswith("Could not identify")), errors[-1])
    raise ValueError(detailed)


def pairing_key(value):
    return unicodedata.normalize("NFKC", str(value)).strip().casefold()


def read_document_for_photo(path, image_stem, confirmed):
    if not confirmed:
        raise ValueError("Pressure data must come from the same fish shown in the photo.")
    if not path:
        raise ValueError("Fusion requires a paired pressure document.")
    path = Path(path)
    result = load_pressure_document(path)
    sample = result.data.get("sample_id")
    if sample is not None:
        if pairing_key(sample) != pairing_key(image_stem):
            raise ValueError("The pressure sample_id does not match the photo filename.")
    elif pairing_key(path.stem) != pairing_key(image_stem):
        raise ValueError(
            "Use the same base filename for the photo and pressure document, or include a matching sample_id in JSON. File extension and letter case may differ."
        )
    result.data["sample_id"] = image_stem
    result.data["_import_summary"] = {
        **result.summary(),
        "source_name": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return result
