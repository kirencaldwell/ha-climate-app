import gzip, os, sys, tempfile
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "custom_components", "room_climate"))  # appended: its select.py must not shadow the stdlib select module
import datalog  # noqa: E402


def test_rows_append_rotate_and_read_back():
    with tempfile.TemporaryDirectory() as d:
        datalog.append(d, {"t": 1}, datetime(2026, 10, 14, 23, 59))
        datalog.append(d, {"t": 2}, datetime(2026, 10, 14, 23, 59, 30))
        datalog.append(d, {"t": 3}, datetime(2026, 10, 15, 0, 0))  # new day: yesterday gets gzipped
        assert sorted(os.listdir(d)) == ["2026-10-14.jsonl.gz", "2026-10-15.jsonl"]
        with gzip.open(os.path.join(d, "2026-10-14.jsonl.gz"), "rt") as f:
            assert len(f.read().splitlines()) == 2
        with open(os.path.join(d, "2026-10-15.jsonl"), "a") as f:
            f.write('{"t": 4, "cut sh')  # power lost mid-write
        assert [r["t"] for r in datalog.read_rows(d)] == [1, 2, 3]
        datalog.append(d, {"t": 5}, datetime(2026, 10, 15, 0, 1))
        assert [r["t"] for r in datalog.read_rows(d)] == [1, 2, 3, 5]  # the cut line doesn't swallow the next one


def test_late_row_for_a_compressed_day_is_added_not_replacing_it():
    # A row stamped 23:59 written after midnight's rotation (the integration's tick and the log's clock race): the
    # compressed day must keep its rows. Replacing the .gz lost 10-31, 11-22, 12-09 and 12-11 to a one-line file.
    with tempfile.TemporaryDirectory() as d:
        for k in range(50):
            datalog.append(d, {"t": k}, datetime(2026, 12, 11, 23, 9 + k // 60, k % 60))
        datalog.append(d, {"t": 100}, datetime(2026, 12, 12, 0, 0))  # 12-11 compressed
        datalog.append(d, {"t": 51}, datetime(2026, 12, 11, 23, 59, 59))  # a late row lands in a new 12-11 plain file
        datalog.append(d, {"t": 101}, datetime(2026, 12, 12, 0, 1))  # ...and is compressed onto the day's .gz
        assert sorted(os.listdir(d)) == ["2026-12-11.jsonl.gz", "2026-12-12.jsonl"]
        assert [r["t"] for r in datalog.read_rows(d)] == list(range(50)) + [51, 100, 101]


if __name__ == "__main__":
    test_rows_append_rotate_and_read_back()
    test_late_row_for_a_compressed_day_is_added_not_replacing_it()
    print("ok")
