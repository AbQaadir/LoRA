"""Offline unit tests for SQL normalization, format checking, and SQLite compilation."""

from __future__ import annotations

from lora_demo.evaluate import (
    check_raw_sql_format,
    check_sqlite_compiles,
    normalize_sql,
    score_prediction,
)


def test_normalize_sql_standardizes_whitespace_casing_and_semicolon() -> None:
    q1 = "SELECT   COUNT( name )  FROM employees WHERE age>=30;"
    q2 = "select count(name) from employees where age >= 30"
    assert normalize_sql(q1) == normalize_sql(q2)

    # Preserves string literal case
    q3 = "SELECT name FROM users WHERE city = 'San Francisco'"
    q4 = "select name from users where city = 'san francisco'"
    assert normalize_sql(q3) != normalize_sql(q4)


def test_check_raw_sql_format_flags_markdown_and_chatter() -> None:
    assert check_raw_sql_format("SELECT COUNT(*) FROM cars WHERE year > 2020") is True
    assert check_raw_sql_format("```sql\nSELECT * FROM cars\n```") is False
    assert check_raw_sql_format("Here is the SQL query:\nSELECT * FROM cars") is False
    assert check_raw_sql_format("SELECT * FROM cars\n\nExplanation: counts cars.") is False
    assert check_raw_sql_format("") is False


def test_check_sqlite_compiles_against_create_table_schema() -> None:
    schema = "CREATE TABLE table_1 (name VARCHAR, age INTEGER, department VARCHAR)"

    ok, err = check_sqlite_compiles(
        schema,
        "SELECT name FROM table_1 WHERE age >= 25 AND department = 'Engineering'",
    )
    assert ok is True
    assert err is None

    bad_col, err_col = check_sqlite_compiles(schema, "SELECT nonexistent_col FROM table_1")
    assert bad_col is False
    assert err_col is not None and "no such column" in err_col.lower()

    bad_syntax, err_syn = check_sqlite_compiles(schema, "Here is the query: SELECT * FROM table_1")
    assert bad_syntax is False
    assert err_syn is not None


def test_score_prediction_distinguishes_raw_vs_markdown_wrapped_sql() -> None:
    schema = "CREATE TABLE scores (player VARCHAR, points INTEGER)"
    gold = "SELECT MAX(points) FROM scores"

    clean = score_prediction(schema, gold, "SELECT MAX(points) FROM scores;")
    assert clean["raw_format_ok"] is True
    assert clean["sqlite_valid"] is True
    assert clean["exact_match"] is True

    wrapped = score_prediction(schema, gold, "```sql\nSELECT MAX(points) FROM scores\n```")
    assert wrapped["raw_format_ok"] is False
    assert wrapped["sqlite_valid"] is False
    assert wrapped["exact_match"] is False
    assert wrapped["extracted_sqlite_valid"] is True
    assert wrapped["extracted_exact_match"] is True
