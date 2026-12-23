from src.evaluation import _extract_json

def test_extract_json_plain():
    assert _extract_json('{"claims":["A fact"]}')["claims"] == ["A fact"]

def test_extract_json_markdown_fence():
    result = _extract_json('```json\n{"claims":[]}\n```')
    assert result["claims"] == []
