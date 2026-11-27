from pathlib import Path

import pytest

from plaka.ocr import is_valid_plate, parse_plate, read_plate

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'


@pytest.mark.parametrize('name', ['plate_1.jpg', 'plate_2.jpg', 'plate_3.jpg'])
def test_example_plates_read_in_turkish_format(name):
    assert is_valid_plate(read_plate(EXAMPLES / name))


@pytest.mark.parametrize('text', ['99 ABC 123', '34 ABCD 123', '34 AB 1', '00 ABC 123', '34ABC123'])
def test_invalid_plates_rejected(text):
    assert not is_valid_plate(text)


def test_parse_plate_normalizes_noise():
    assert parse_plate('TR 34-abc 123') == '34 ABC 123'
    assert parse_plate('99 ABC 123') is None


def test_cli_read_uses_detector(monkeypatch, capsys):
    from plaka.cli import main
    monkeypatch.setattr('sys.argv', ['plaka', 'read', str(EXAMPLES.parent / 'araba.jpg')])
    main()
    assert capsys.readouterr().out.strip() == '35 WEB 001'
