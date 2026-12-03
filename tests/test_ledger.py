import json

from apms.ledger import AuditLedger, read, verify


def test_chain_verifies_and_detects_tampering(tmp_path):
    led = AuditLedger()
    for i in range(20):
        led.append(i, "EXECUTED", "C001", orders=[["GOVT_S", "BUY", i + 0.5]])
    led.write(tmp_path / "l.jsonl")
    entries = read(tmp_path / "l.jsonl")
    assert verify(entries)

    tampered = json.loads(json.dumps(entries))
    tampered[7]["data"]["orders"][0][2] = 1e9
    assert not verify(tampered)
    assert not verify(entries[:5] + entries[6:])  # dropped entry
    swapped = entries[:]
    swapped[3], swapped[4] = swapped[4], swapped[3]
    assert not verify(swapped)
