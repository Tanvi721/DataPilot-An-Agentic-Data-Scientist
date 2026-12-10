import sqlite3

import pandas as pd
import pytest

from app.datastore import Workspace, sanitize_name, unique_names
from scripts.make_sample_data import generate


@pytest.fixture
def ws(tmp_path):
    w = Workspace.create(tmp_path / "ws", "w1", "demo")
    w.load_files(generate(tmp_path / "sample", n_customers=300))
    return w


def test_loads_tables_and_profiles(ws):
    assert set(ws.table_names()) == {"customers", "orders", "support_tickets"}
    customers = next(t for t in ws.schema() if t.name == "customers")
    cols = {c.name: c for c in customers.columns}
    assert customers.n_rows == 300
    assert cols["signup_date"].dtype == "date"
    assert cols["age"].dtype == "integer"
    assert cols["monthly_spend"].dtype == "real"
    assert set(cols["region"].samples) <= {"North", "South", "East", "West"}
    assert "TABLE customers" in ws.schema_text()


def test_workspace_reopens_from_disk(ws, tmp_path):
    again = Workspace.open(tmp_path / "ws", "w1")
    assert again.table_names() == ws.table_names()
    with pytest.raises(KeyError):
        Workspace.open(tmp_path / "ws", "nope")
    with pytest.raises(KeyError):
        Workspace.open(tmp_path / "ws", "../etc")


def test_queries_run_and_truncate(ws):
    result = ws.run_query("SELECT region, COUNT(*) AS n FROM customers GROUP BY region")
    assert result.columns == ["region", "n"]
    assert sum(r[1] for r in result.rows) == 300
    limited = ws.run_query("SELECT * FROM customers", row_limit=10)
    assert len(limited.rows) == 10 and limited.truncated


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO customers (customer_id) VALUES (999999)",
        "DELETE FROM customers",
        "DROP TABLE customers",
        "PRAGMA table_info(customers)",
        "ATTACH DATABASE ':memory:' AS x",
    ],
)
def test_database_connection_is_read_only(ws, sql):
    with pytest.raises(sqlite3.Error):
        ws.run_query(sql)
    assert ws.run_query("SELECT COUNT(*) FROM customers").rows[0][0] == 300


def test_runaway_query_is_interrupted(ws):
    with pytest.raises(sqlite3.OperationalError):
        ws.run_query(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c",
            timeout_s=1,
        )


def test_name_sanitising():
    assert sanitize_name("Order Date") == "order_date"
    assert sanitize_name("2021 Sales") == "c_2021_sales"
    assert sanitize_name("  ") == "c_unnamed"
    assert unique_names(["A b", "a_b", "A-B"]) == ["a_b", "a_b_2", "a_b_3"]


def test_excel_and_sqlite_and_bad_inputs(tmp_path):
    ws = Workspace.create(tmp_path / "ws", "x1", "mixed")
    xlsx = tmp_path / "Sales Data.xlsx"
    with pd.ExcelWriter(xlsx) as writer:
        pd.DataFrame({"Order Date": ["2024-01-05", "2024-02-07"], "Revenue ($)": [10.5, 20.0]}).to_excel(
            writer, sheet_name="Q1", index=False
        )
        pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="Other", index=False)
    db = tmp_path / "legacy.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE products (id INTEGER, name TEXT)")
    con.execute("INSERT INTO products VALUES (1, 'Widget')")
    con.commit()
    con.close()
    added = ws.load_files([xlsx, db])
    assert "sales_data_q1" in added and "products" in added
    cols = {c.name: c for t in ws.schema() if t.name == "sales_data_q1" for c in t.columns}
    assert "order_date" in cols and "revenue" in cols
    assert cols["order_date"].dtype == "date"

    bad = tmp_path / "notes.pdf"
    bad.write_bytes(b"%PDF")
    with pytest.raises(ValueError):
        ws.load_files([bad])
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(ValueError):
        ws.load_files([empty])
    notdb = tmp_path / "fake.sqlite"
    notdb.write_text("this is not a database")
    with pytest.raises(ValueError):
        ws.load_files([notdb])
