import json

from apms.cli import main


def test_run_and_verify(tmp_path):
    out = tmp_path / "out"
    code = main(["run", "--scenario", "adversarial", "--days", "80", "--seed", "3", "--out", str(out),
                 "--workers", "1"])
    assert code == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["all_invariants_hold"] is True
    assert (out / "report.html").read_text().startswith("<!DOCTYPE html>")
    assert main(["verify-ledger", str(out / "adversarial" / "audit_ledger.jsonl")]) == 0
    entries = [json.loads(x) for x in (out / "adversarial" / "audit_ledger.jsonl").read_text().splitlines()]
    entries[3]["data"]["capital"] = 1.0  # rewrite history
    (out / "tampered.jsonl").write_text("\n".join(json.dumps(e) for e in entries))
    assert main(["verify-ledger", str(out / "tampered.jsonl")]) == 1

def test_generate_and_run_from_files(tmp_path):
    d = tmp_path / "data"
    assert main(["generate-data", "--out", str(d), "--days", "120"]) == 0
    code = main(["run", "--scenario", "baseline", "--clients", str(d / "clients.json"),
                 "--universe", str(d / "universe.json"), "--prices", str(d / "prices.csv"),
                 "--out", str(tmp_path / "o"), "--workers", "1"])
    assert code == 0
