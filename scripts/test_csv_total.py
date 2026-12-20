"""Tests for csv_total.py with temporary files."""
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from csv_total import total

SCRIPT = Path(__file__).with_name("csv_total.py")


class CsvTotal(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "data.csv"

    def write(self, text):
        self.path.write_text(text, encoding="utf-8")

    def run_script(self, *args):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)],
                              capture_output=True, text=True)

    def test_prints_the_total_of_the_chosen_column(self):
        self.write("name,price,count\napple,1.50,3\npear,2.25,4\n")
        for column, expected in [("price", "3.75"), ("count", "7")]:
            p = self.run_script(self.path, column)
            self.assertEqual((p.returncode, p.stdout.strip()), (0, expected))

    def test_decimals_add_up_exactly(self):
        self.write("x\n0.1\n0.2\n-0.3\n")
        self.assertEqual(total(self.path, "x"), 0)

    def test_empty_cells_short_rows_and_quotes(self):
        self.write('name,x\n"a, b",5\nc,\nd\n')
        self.assertEqual(total(self.path, "x"), Decimal(5))

    def test_no_rows_gives_zero(self):
        self.write("x\n")
        self.assertEqual(total(self.path, "x"), 0)

    def test_byte_order_mark_from_excel(self):
        self.write("\ufeffx,y\n2,3\n")
        self.assertEqual(total(self.path, "x"), 2)

    def test_bad_number_names_its_line(self):
        for bad in ("abc", "nan", "inf"):
            self.write(f"x\n1\n{bad}\n")
            with self.assertRaisesRegex(ValueError, f"line 3: '{bad}'"):
                total(self.path, "x")

    def test_missing_column_empty_file_and_missing_file_fail_cleanly(self):
        self.write("x,y\n1,2\n")
        p = self.run_script(self.path, "z")
        self.assertEqual((p.returncode, p.stdout), (1, ""))
        self.assertIn("no column 'z', found: x, y", p.stderr)
        self.write("")
        self.assertEqual(self.run_script(self.path, "x").returncode, 1)
        p = self.run_script(self.path.with_name("none.csv"), "x")
        self.assertEqual(p.returncode, 1)
        self.assertNotIn("Traceback", p.stderr)


if __name__ == "__main__":
    unittest.main()
