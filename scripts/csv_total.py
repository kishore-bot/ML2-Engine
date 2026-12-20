"""Print the total of one column in a CSV file that has a header row."""
import argparse
import csv
from decimal import Decimal, InvalidOperation
import sys


def total(path, column):
    """Add up a column exactly. Empty cells are skipped, other text is an error."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if column not in (rows.fieldnames or []):
            raise ValueError(f"no column {column!r}, found: {', '.join(rows.fieldnames or []) or 'none'}")
        result = Decimal(0)
        for row in rows:
            cell = (row[column] or "").strip()
            if not cell:
                continue
            try:
                value = Decimal(cell)
            except InvalidOperation:
                value = None
            if value is None or not value.is_finite():
                raise ValueError(f"line {rows.line_num}: {cell!r} is not a number")
            result += value
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file")
    p.add_argument("column")
    a = p.parse_args()
    try:
        print(f"{total(a.file, a.column):f}")
    except (OSError, ValueError, csv.Error) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
