from unittest.mock import patch
import pytest
from main import main


def test_main(capsys):
    # Mock sys.argv to mock calling main with no args (which exits with 1)
    with patch("sys.argv", ["main.py"]):
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 1
        captured = capsys.readouterr()
        assert "Error: No movie files specified to process" in captured.err


def test_parse_time_str():
    from main import parse_time_str
    # H:MM:SS format
    assert parse_time_str("1:15:30") == 3600 + 15 * 60 + 30
    assert parse_time_str("00:05:00") == 300
    
    # MM:SS format
    assert parse_time_str("02:30") == 150
    assert parse_time_str("0:45") == 45
    
    # Float/int seconds format
    assert parse_time_str("300") == 300.0
    assert parse_time_str("45.5") == 45.5
    
    # None/Empty
    assert parse_time_str(None) is None
    assert parse_time_str("") is None
    
    # Invalid formats should raise ArgumentTypeError
    with pytest.raises(Exception):
        parse_time_str("invalid")
    with pytest.raises(Exception):
        parse_time_str("1:2:3:4")

