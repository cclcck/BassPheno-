import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pressure_io import load_pressure_document
from test_pressure_io import rows


class DocumentTests(unittest.TestCase):
    def test_text_pdf(self):
        from reportlab.pdfgen import canvas
        from reportlab.platypus import Table

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fish.pdf"
            c = canvas.Canvas(str(p))
            t = Table(rows(), colWidths=[100] * 4, rowHeights=17)
            t.setStyle([("GRID", (0, 0), (-1, -1), 0.5, "black")])
            t.wrapOn(c, 450, 700)
            t.drawOn(c, 40, 300)
            c.save()
            d = load_pressure_document(p)
            self.assertEqual(d.data["global_force_N"], [0.2, 0.3, 9.1])
            self.assertFalse(d.used_ocr)

    def test_scanned_pdf(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fish.pdf"
            im = Image.new("RGB", (1300, 1500), "white")
            draw = ImageDraw.Draw(im)
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 30)
            data = (
                [["Index", "Fx (N)", "Fy (N)", "Fz (N)"]]
                + [[str(i), "0.1", "0.2", "1.0"] for i in range(25)]
                + [["Global", "0.2", "0.3", "9.1"]]
            )
            for y, row in enumerate(data):
                for x, value in enumerate(row):
                    draw.text((50 + x * 300, 35 + y * 51), value, font=font, fill="black")
            im.save(p, "PDF", resolution=100)
            d = load_pressure_document(p)
            self.assertTrue(d.used_ocr)
            self.assertTrue(d.summary()["review_required"])
            self.assertEqual(d.data["point_forces_N"][0], [0.1, 0.2, 1.0])
            self.assertEqual(d.data["global_force_N"], [0.2, 0.3, 9.1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
