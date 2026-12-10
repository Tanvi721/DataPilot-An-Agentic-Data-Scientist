from app.charts import suggest_chart
from app.privacy import mask_rows
from app.utils import as_bool, extract_json, sanitize_json


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert extract_json('Sure! {"a": "x}y"} hope that helps') == {"a": "x}y"}
    assert extract_json("no json here") is None
    assert extract_json("") is None and extract_json(None) is None
    assert extract_json("[1, 2]") is None


def test_as_bool():
    assert as_bool("TRUE", False) is True and as_bool("no", True) is False and as_bool(None, True) is True


def test_sanitize_json():
    import numpy as np

    out = sanitize_json({"a": float("nan"), "b": [np.float64(1.5), np.int64(2)], "c": float("inf")})
    assert out == {"a": None, "b": [1.5, 2], "c": None}


def test_chart_suggestions():
    assert suggest_chart(["region", "n"], [["N", 3], ["S", 4]])["type"] == "bar"
    assert suggest_chart(
        ["region", "n"], [["N", 3], ["S", 4]], "Create a pie chart"
    )["type"] == "pie"
    assert suggest_chart(["month", "rev"], [["2024-01", 3], ["2024-02", 4]])["type"] == "line"
    assert suggest_chart(["a", "b"], [[1, 2], [2, 3]])["type"] == "scatter"
    assert suggest_chart(["only"], [[1], [2]]) is None
    assert suggest_chart(["a", "b"], [["x", "y"], ["z", "w"]]) is None
    assert suggest_chart(["a", "b"], [["x", 1]]) is None


def test_pii_masking_by_column_and_by_value():
    rows = mask_rows(
        ["name", "email", "note", "signup", "amount"],
        [["Asha", "asha@example.com", "call +91 98765 43210 now", "2024-01-15 10:30:00", 12.5]],
    )
    assert rows[0][0] == "Asha"
    assert rows[0][1] == "***"
    assert "98765" not in rows[0][2] and "call" in rows[0][2]
    assert rows[0][3] == "2024-01-15 10:30:00"  # timestamps are not phone numbers
    assert rows[0][4] == 12.5
    assert mask_rows(["text"], [["mail me at a.b@x.org"]])[0][0] == "mail me at ***@***"


def test_sql_eval_comparison_ignores_names_order_and_float_noise():
    from scripts.evaluate_sql import compare_results

    gold = [["North", 10], ["South", 4.123]]
    assert compare_results(gold, [["South", 4.1229], ["North", 10.0]])
    assert not compare_results(gold, [["South", 4.5], ["North", 10]])
    assert not compare_results(gold, [["North", 10]])
    assert compare_results(gold, [["North", 10], ["South", 4.12]], ordered=True)
    assert not compare_results(gold, [["South", 4.12], ["North", 10]], ordered=True)
