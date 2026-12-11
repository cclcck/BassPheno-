import unittest
import tempfile
import csv
import json
from pathlib import Path
from pressure_io import Table, parse_tables, load_pressure_document, read_document_for_photo


def rows():
    return (
        [("Array index", "Fx (N)", "Fy (N)", "Fz (N)")]
        + [(i, i / 100, -i / 100, 1 + i / 100) for i in range(25)]
        + [("Global", 0.2, 0.3, 9.1)]
    )


class PressureIOTests(unittest.TestCase):
    def test_zero_index_with_all_zero_forces_is_not_blank(self):
        r = rows()
        r[1] = (0, 0, 0, 0)
        self.assertEqual(parse_tables([Table("p", r)]).data["point_forces_N"][0], [0.0, 0.0, 0.0])

    def test_original_schema(self):
        self.assertEqual(
            parse_tables([Table("Pressure", rows())]).data["global_force_N"], [0.2, 0.3, 9.1]
        )

    def test_header_case_order_and_extra_columns(self):
        r = [("Note", "fZ (n)", "POINT_ID", "f_x [N]", "FORCE Y (N)")]
        r += [("ignored", z, i, x, y) for i, x, y, z in reversed(rows()[1:])]
        d = parse_tables([Table("any name", r)]).data
        self.assertEqual(d["point_forces_N"][24], [0.24, -0.24, 1.24])

    def test_chinese_and_one_based(self):
        r = (
            [("\u7f16\u53f7", "X\u8f74\u529b (N)", "Y\u8f74\u529b (N)", "Z\u8f74\u529b (N)")]
            + [(i + 1, x, y, z) for i, x, y, z in rows()[1:-1]]
            + [("\u6574\u4f53\u529b", 0.2, 0.3, 9.1)]
        )
        self.assertEqual(
            parse_tables([Table("\u6570\u636e", r)]).data["point_forces_N"][0], [0, 0, 1]
        )

    def test_units(self):
        r = [("Index", "Fx (mN)", "Fy (mN)", "Fz (mN)")] + [
            (i, x * 1000, y * 1000, z * 1000) for i, x, y, z in rows()[1:]
        ]
        self.assertEqual(parse_tables([Table("p", r)]).data["global_force_N"], [0.2, 0.3, 9.1])

    def test_missing_global_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "separately measured"):
            parse_tables([Table("p", rows()[:-1])])

    def test_conflicting_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            parse_tables([Table("p", rows() + [(0, 2, 3, 4)])])

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            parse_tables([Table("p", rows() + [(2, float("nan"), 0, 0)])])

    def test_boolean_rejected(self):
        r = rows()
        r[1] = (0, True, 0, 0)
        with self.assertRaises(ValueError):
            parse_tables([Table("p", r)])

    def test_formula_rejected(self):
        r = rows()
        r[1] = (0, "=1+2", 0, 0)
        with self.assertRaises(ValueError):
            parse_tables([Table("p", r)])

    def test_encoding_delimiters(self):
        with tempfile.TemporaryDirectory() as td:
            for delimiter, ext, encoding in [
                (",", ".csv", "utf-8-sig"),
                (";", ".txt", "gb18030"),
                ("\t", ".tsv", "utf-16"),
            ]:
                p = Path(td) / ("fish" + ext)
                with p.open("w", encoding=encoding, newline="") as f:
                    csv.writer(f, delimiter=delimiter).writerows(rows())
                d = read_document_for_photo(p, "FISH", True)
                self.assertEqual(d.data["global_force_N"], [0.2, 0.3, 9.1])

    def test_whitespace_txt(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fish.txt"
            p.write_text("\n".join("  ".join(map(str, row)) for row in rows()), encoding="utf-8")
            self.assertEqual(
                load_pressure_document(p).data["point_forces_N"][1], [0.01, -0.01, 1.01]
            )

    def test_any_excel_sheet_and_header_offset(self):
        from openpyxl import Workbook

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fish.xlsx"
            b = Workbook()
            s = b.active
            s.title = "My export"
            s.append(["Instrument export"])
            s.append([])
            for row in rows():
                s.append(row)
            b.save(p)
            self.assertEqual(load_pressure_document(p).data["global_force_N"], [0.2, 0.3, 9.1])

    def test_json_case_normalized(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "data.json"
            p.write_text(
                json.dumps(
                    {
                        "SAMPLE_ID": "fish",
                        "POINT_FORCES_N": [[0, 0, 1]] * 25,
                        "GLOBAL_FORCE_N": [0, 0, 9],
                    }
                )
            )
            self.assertEqual(
                read_document_for_photo(p, "fish", True).data["global_force_N"], [0, 0, 9]
            )
            with self.assertRaises(ValueError):
                read_document_for_photo(p, "other", True)

    def test_wide(self):
        headers = [f"p{i:02d}_{a}" for i in range(25) for a in ("Fx", "Fy", "Fz")] + [
            "Global_Fx",
            "Global_Fy",
            "Global_Fz",
        ]
        d = parse_tables([Table("wide", [headers, [0, 0, 1] * 25 + [0.2, 0.3, 9.1]])]).data
        self.assertEqual(d["global_force_N"], [0.2, 0.3, 9.1])

    def test_ocr_requires_review(self):
        self.assertTrue(parse_tables([Table("scan", rows(), True)]).summary()["review_required"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
