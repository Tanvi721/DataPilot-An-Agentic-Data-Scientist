import pytest

from app.sql_guard import SQLGuardError, extract_sql, validate_sql


def test_accepts_select_and_cte():
    assert validate_sql("SELECT 1;") == "SELECT 1"
    assert validate_sql("WITH a AS (SELECT 1 AS x) SELECT x FROM a").startswith("WITH")


def test_replace_function_and_keywords_in_strings_are_fine():
    validate_sql("SELECT REPLACE(name, 'a', 'b') FROM t")
    validate_sql("SELECT 'drop table users' AS note")
    validate_sql("SELECT created_at, updated_at FROM t")  # identifiers containing keywords


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ;  ",
        "INSERT INTO t VALUES (1)",
        "DROP TABLE t",
        "SELECT 1; DROP TABLE t",
        "WITH x AS (SELECT 1) DELETE FROM t",
        "PRAGMA table_info(t)",
        "ATTACH DATABASE 'x' AS y",
        "UPDATE t SET a = 1",
        "SELECT 1 /* hi */; SELECT 2",
    ],
)
def test_rejects_unsafe_sql(sql):
    with pytest.raises(SQLGuardError):
        validate_sql(sql)


def test_comment_cannot_hide_second_statement():
    with pytest.raises(SQLGuardError):
        validate_sql("SELECT 1 -- harmless\n; DROP TABLE t")


def test_extract_sql_from_fence_and_chatter():
    assert extract_sql("Here you go:\n```sql\nSELECT a FROM t\n```\nHope it helps") == "SELECT a FROM t"
    assert extract_sql("SELECT a FROM t") == "SELECT a FROM t"
    assert extract_sql("Sure! select a from t") == "select a from t"
    assert extract_sql(None) == ""
