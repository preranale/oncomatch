import csv
import importlib.util
from pathlib import Path

import pytest

root = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("apply_labels", root / "scripts" / "apply_labels.py")
al = importlib.util.module_from_spec(spec)
spec.loader.exec_module(al)


def write_sample(p, human_first=True):
    rows = [{"id": "0", "nct_id": "N", "kind": "inclusion", "line": "Age >= 18", "system_output": "age >= (18.0,)", "label": "correct" if human_first else "", "note": ""},
            {"id": "1", "nct_id": "N", "kind": "inclusion", "line": "Consent", "system_output": "(abstained)", "label": "", "note": ""},
            {"id": "2", "nct_id": "N", "kind": "exclusion", "line": "AST", "system_output": "brain_mets has (True,)", "label": "", "note": ""}]
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_labels(p, labels):
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "note"])
        for i, l in enumerate(labels):
            w.writerow([i, l, ""])


def test_merge_keeps_human_labels_and_marks_labeler(tmp_path):
    write_sample(tmp_path / "s.csv")
    write_labels(tmp_path / "l.csv", ["wrong", "not_covered", "wrong"])
    rows = al.merge(tmp_path / "s.csv", tmp_path / "l.csv", tmp_path / "o.csv")
    assert [(r["label"], r["labeler"]) for r in rows] == [("correct", "human"), ("not_covered", "claude"), ("wrong", "claude")]


def test_labels_that_do_not_fit_the_row_are_rejected(tmp_path):
    write_sample(tmp_path / "s.csv", human_first=False)
    write_labels(tmp_path / "l.csv", ["correct", "correct", "wrong"])  # 'correct' on an abstained line
    with pytest.raises(ValueError):
        al.merge(tmp_path / "s.csv", tmp_path / "l.csv", tmp_path / "o.csv")


def test_summary_counts(tmp_path):
    write_sample(tmp_path / "s.csv")
    write_labels(tmp_path / "l.csv", ["x", "missed", "partial"])
    s = al.summarise(al.merge(tmp_path / "s.csv", tmp_path / "l.csv", tmp_path / "o.csv"))
    assert "Parsed lines: 2" in s and "missed 1" in s and "brain_mets" in s
