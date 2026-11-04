from src.ear import export_constants


def test_generated_file_in_sync():
    committed = export_constants.OUT.read_bytes().decode("utf-8").replace("\r\n", "\n")  # tolerate autocrlf checkouts
    assert export_constants.render() == committed, "run: python -m src.ear.export_constants"
