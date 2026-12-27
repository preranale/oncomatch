import csv
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("label_cli", Path(__file__).resolve().parent.parent / "scripts" / "label_cli.py")
label_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(label_cli)


def make(tmp_path):
    p = tmp_path / "s.csv"
    rows = [
        {"id": "0", "nct_id": "N1", "kind": "inclusion", "line": "Age 18 or older", "system_output": "age >= (18.0,)", "label": "", "note": ""},
        {"id": "1", "nct_id": "N1", "kind": "inclusion", "line": "Signed consent", "system_output": "(abstained)", "label": "", "note": ""},
        {"id": "2", "nct_id": "N1", "kind": "exclusion", "line": "AST <= 2.5 x ULN (liver metastases)", "system_output": "brain_mets has (True,)", "label": "", "note": ""},
    ]
    label_cli.save(p, rows)
    return p


def feed(answers):
    it = iter(answers)
    return lambda prompt="": next(it)


def read(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_labels_are_saved_with_notes_and_invalid_keys_are_rejected(tmp_path):
    p = make(tmp_path)
    label_cli.run(p, inp=feed(["c", "c", "n", "w liver enzyme, not brain"]), out=lambda *a: None)
    rows = read(p)
    assert [r["label"] for r in rows] == ["correct", "not_covered", "wrong"]
    assert rows[2]["note"] == "liver enzyme, not brain"


def test_quit_saves_progress_and_resume_continues_where_it_stopped(tmp_path):
    p = make(tmp_path)
    label_cli.run(p, inp=feed(["c", "q"]), out=lambda *a: None)
    assert [r["label"] for r in read(p)] == ["correct", "", ""]
    label_cli.run(p, inp=feed(["m", "p"]), out=lambda *a: None)
    assert [r["label"] for r in read(p)] == ["correct", "missed", "partial"]


def test_undo_clears_the_previous_label_and_limit_stops_early(tmp_path):
    p = make(tmp_path)
    label_cli.run(p, inp=feed(["c", "u", "w", "q"]), out=lambda *a: None)
    assert [r["label"] for r in read(p)] == ["wrong", "", ""]
    p2 = make(tmp_path)
    label_cli.run(p2, limit=1, inp=feed(["c"]), out=lambda *a: None)
    assert [r["label"] for r in read(p2)] == ["correct", "", ""]
