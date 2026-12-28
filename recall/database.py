"""A small, standard-library-only fixed-schema Python database.

On disk: a 4 KB header, followed by 4 KB fixed-record pages. Integers
are little-endian, so existing RDB1 files remain readable.
"""
import csv
import os
from pathlib import Path
import struct
import tempfile

PAGE_SIZE = 4096
COLUMNS = (
    "student_id", "problem_id", "topic_id", "difficulty", "day",
    "solve_minutes", "hints", "confidence", "review_no", "remembered",
)
RECORD = struct.Struct("<10I")
HEADER = struct.Struct("<4sII")
ROWS_PER_PAGE = PAGE_SIZE // RECORD.size
MAX_UINT = 2**32 - 1


class Database:
    """Persistent educational bulk store, with sequential and filtered reads."""

    def __init__(self, filename):
        self.path = Path(filename)

    @staticmethod
    def validate(row):
        values = tuple(row)
        if len(values) != len(COLUMNS):
            raise ValueError("Expected exactly ten fields")
        if any(not isinstance(v, int) or not 0 <= v <= MAX_UINT for v in values):
            raise ValueError("Fields must be unsigned 32-bit integers")
        if not 1 <= values[3] <= 3 or not 1 <= values[7] <= 5 or values[9] not in (0, 1):
            raise ValueError("Invalid difficulty, confidence or remembered field")
        return values

    def write_records(self, rows):
        """Replace the snapshot. Validate first and atomically replace on success."""
        rows = [self.validate(row) for row in rows]
        if len(rows) > MAX_UINT:
            raise ValueError("Too many records")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
                temp_path = Path(f.name)
                header = bytearray(PAGE_SIZE)
                HEADER.pack_into(header, 0, b"RDB1", len(rows), RECORD.size)
                f.write(header)
                for start in range(0, len(rows), ROWS_PER_PAGE):
                    page = bytearray(PAGE_SIZE)
                    for slot, row in enumerate(rows[start:start + ROWS_PER_PAGE]):
                        RECORD.pack_into(page, slot * RECORD.size, *row)
                    f.write(page)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, self.path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
        return len(rows)

    def import_csv(self, filename):
        """Read a CSV with the exact database schema and persist it."""
        with open(filename, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            if tuple(next(reader, [])) != COLUMNS:
                raise ValueError("Unexpected CSV schema")
            def rows():
                for row in reader:
                    if not row:
                        continue
                    if any(not v or any(c not in "0123456789" for c in v) for v in row):
                        raise ValueError("Invalid CSV field")
                    yield tuple(map(int, row))
            return self.write_records(rows())

    def read_records(self, student_id=None):
        """Yield dictionaries from persisted pages; optional exact student filter."""
        with self.path.open("rb") as f:
            header = f.read(PAGE_SIZE)
            if len(header) != PAGE_SIZE:
                raise ValueError("Truncated database header")
            magic, count, record_size = HEADER.unpack_from(header)
            if magic != b"RDB1" or record_size != RECORD.size:
                raise ValueError("Unsupported database format")
            page_count = (count + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
            if os.fstat(f.fileno()).st_size != (1 + page_count) * PAGE_SIZE:
                raise ValueError("Invalid file size")
            remaining = count
            for _ in range(page_count):
                page = f.read(PAGE_SIZE)
                if len(page) != PAGE_SIZE:
                    raise ValueError("Truncated database page")
                used = min(remaining, ROWS_PER_PAGE)
                for slot in range(used):
                    row = self.validate(RECORD.unpack_from(page, slot * RECORD.size))
                    if student_id is None or row[0] == student_id:
                        yield dict(zip(COLUMNS, row))
                remaining -= used

    def export_csv(self, filename, student_id=None):
        """Export records to CSV, optionally restricted to a student."""
        if Path(filename).resolve() == self.path.resolve():
            raise ValueError("Export must not overwrite the database")
        count = 0
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            for row in self.read_records(student_id):
                writer.writerow(row)
                count += 1
        return count
