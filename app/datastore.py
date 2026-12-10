"""Workspace = one uploaded dataset, stored as a SQLite database with a cached data profile."""
from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_DATA_SUFFIXES = {".csv", ".xlsx", ".xls", ".sqlite", ".sqlite3", ".db"}
_NUMERIC_DECL = ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")

# SQLite authorizer action codes (literal ints so we do not depend on the Python version)
_SQLITE_READ, _SQLITE_SELECT, _SQLITE_FUNCTION, _SQLITE_RECURSIVE = 20, 21, 31, 33
_ALLOWED_ACTIONS = {_SQLITE_READ, _SQLITE_SELECT, _SQLITE_FUNCTION, _SQLITE_RECURSIVE}


# ----------------------------------------------------------------------------- naming
def sanitize_name(name: Any, prefix: str = "c") -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()
    if not s:
        s = f"{prefix}_unnamed"
    if s[0].isdigit():
        s = f"{prefix}_{s}"
    return s


def unique_names(names: list[Any], prefix: str = "c", taken: set[str] | None = None) -> list[str]:
    seen = set(taken or ())
    out: list[str] = []
    for raw in names:
        base = sanitize_name(raw, prefix)
        candidate, i = base, 2
        while candidate in seen:
            candidate = f"{base}_{i}"
            i += 1
        seen.add(candidate)
        out.append(candidate)
    return out


def _q(identifier: str) -> str:
    """Quote a SQL identifier."""
    return '"' + identifier.replace('"', '""') + '"'


# ----------------------------------------------------------------------------- data model
@dataclass
class ColumnInfo:
    name: str
    dtype: str  # integer | real | text | date
    n_distinct: int = 0
    null_pct: float = 0.0
    min: Any = None
    max: Any = None
    mean: float | None = None
    samples: list[str] = field(default_factory=list)


@dataclass
class TableInfo:
    name: str
    n_rows: int
    columns: list[ColumnInfo]


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool = False


# ----------------------------------------------------------------------------- loading helpers
def _read_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=encoding)
            if df.shape[1] == 1:  # maybe a different delimiter
                try:
                    alt = pd.read_csv(path, encoding=encoding, sep=None, engine="python")
                    if alt.shape[1] > 1:
                        df = alt
                except Exception:
                    pass
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"{path.name} is empty.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"{path.name} is not a valid CSV file: {exc}") from exc
    raise ValueError(f"Could not decode {path.name}: {last_error}")


def _looks_like_date_strings(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    pattern = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")
    return bool(sample.map(lambda v: bool(pattern.match(v.strip()))).mean() >= 0.9)


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitise column names, normalise dates to ISO strings, booleans to ints."""
    df = df.copy()
    df.columns = unique_names(list(df.columns), prefix="col")
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            df[col] = series.astype("Int64").astype(object).where(series.notna(), None)
            continue
        if pd.api.types.is_datetime64_any_dtype(series):
            parsed = pd.to_datetime(series, errors="coerce")
        elif not pd.api.types.is_numeric_dtype(series) and _looks_like_date_strings(series):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(series, errors="coerce")
            non_null = series.notna().sum()
            if non_null == 0 or parsed.notna().sum() / non_null < 0.95:
                continue
        else:
            continue
        has_time = bool(((parsed.dt.hour != 0) | (parsed.dt.minute != 0) | (parsed.dt.second != 0)).any())
        fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
        df[col] = parsed.dt.strftime(fmt).astype(object).where(parsed.notna(), None)
    return df


def _clean_value(v: Any) -> Any:
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {r[0] for r in rows}


# ----------------------------------------------------------------------------- workspace
class Workspace:
    def __init__(self, root: Path, workspace_id: str) -> None:
        self.id = workspace_id
        self.root = Path(root) / workspace_id
        self.db_path = self.root / "data.sqlite"
        self.meta_path = self.root / "meta.json"
        self._lock = threading.RLock()
        self._meta: dict[str, Any] = {"name": workspace_id, "tables": []}
        if self.meta_path.exists():
            self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

    # -- construction --------------------------------------------------------
    @classmethod
    def create(cls, root: Path, workspace_id: str, name: str | None = None) -> "Workspace":
        ws = cls(root, workspace_id)
        ws.root.mkdir(parents=True, exist_ok=True)
        ws._meta["name"] = name or workspace_id
        ws._save_meta()
        return ws

    @classmethod
    def open(cls, root: Path, workspace_id: str) -> "Workspace":
        if not re.fullmatch(r"[0-9a-zA-Z_-]+", workspace_id or ""):
            raise KeyError(f"Unknown workspace: {workspace_id!r}")
        if not (Path(root) / workspace_id / "meta.json").exists():
            raise KeyError(f"Unknown workspace: {workspace_id!r}")
        return cls(root, workspace_id)

    @property
    def name(self) -> str:
        return str(self._meta.get("name", self.id))

    def _save_meta(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._meta, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(self.meta_path)

    # -- loading data ----------------------------------------------------------
    def load_files(self, paths: list[Path]) -> list[str]:
        """Load CSV / Excel / SQLite files into the workspace database. Returns new table names."""
        added: list[str] = []
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            try:
                for path in paths:
                    path = Path(path)
                    suffix = path.suffix.lower()
                    if suffix not in SUPPORTED_DATA_SUFFIXES:
                        raise ValueError(
                            f"Unsupported file type {suffix!r}. Use CSV, XLSX, or SQLite files."
                        )
                    if suffix == ".csv":
                        frames = [(path.stem, _read_csv(path))]
                    elif suffix in {".xlsx", ".xls"}:
                        try:
                            sheets = pd.read_excel(path, sheet_name=None)
                        except Exception as exc:
                            raise ValueError(f"Could not read {path.name}: {exc}") from exc
                        if len(sheets) == 1:
                            frames = [(path.stem, next(iter(sheets.values())))]
                        else:
                            frames = [(f"{path.stem}_{sheet}", df) for sheet, df in sheets.items()]
                    else:
                        try:
                            added.extend(self._copy_sqlite(conn, path))
                        except sqlite3.DatabaseError as exc:
                            raise ValueError(f"{path.name} is not a valid SQLite database: {exc}") from exc
                        continue
                    for raw_name, df in frames:
                        if df.empty or df.shape[1] == 0:
                            raise ValueError(f"{path.name} ({raw_name}) contains no data.")
                        (table,) = unique_names([raw_name], prefix="t", taken=_existing_tables(conn))
                        _prepare_frame(df).to_sql(table, conn, index=False, if_exists="fail")
                        added.append(table)
                conn.commit()
            finally:
                conn.close()
            self.refresh_profile()
        return added

    def _copy_sqlite(self, conn: sqlite3.Connection, path: Path) -> list[str]:
        conn.execute("ATTACH DATABASE ? AS src", (str(path),))
        added: list[str] = []
        try:
            names = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM src.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            for old in names:
                (new,) = unique_names([old], prefix="t", taken=_existing_tables(conn))
                conn.execute(f"CREATE TABLE {_q(new)} AS SELECT * FROM src.{_q(old)}")
                added.append(new)
            conn.commit()
        finally:
            conn.execute("DETACH DATABASE src")
        return added

    # -- profiling ------------------------------------------------------------------
    def refresh_profile(self) -> list[TableInfo]:
        tables: list[TableInfo] = []
        conn = sqlite3.connect(self.db_path)
        try:
            names = sorted(_existing_tables(conn))
            for name in names:
                tables.append(self._profile_table(conn, name))
        finally:
            conn.close()
        self._meta["tables"] = [asdict(t) for t in tables]
        self._save_meta()
        return tables

    @staticmethod
    def _profile_table(conn: sqlite3.Connection, table: str) -> TableInfo:
        info = conn.execute(f"PRAGMA table_info({_q(table)})").fetchall()
        n_rows = conn.execute(f"SELECT COUNT(*) FROM {_q(table)}").fetchone()[0]
        cols = [(r[1], (r[2] or "").upper()) for r in info]
        is_numeric = {c: any(tok in decl for tok in _NUMERIC_DECL) for c, decl in cols}

        exprs: list[str] = []
        for c, _ in cols:
            qc = _q(c)
            exprs += [f"COUNT({qc})", f"COUNT(DISTINCT {qc})", f"MIN({qc})", f"MAX({qc})"]
            exprs.append(f"AVG({qc})" if is_numeric[c] else "NULL")
        stats = conn.execute(f"SELECT {', '.join(exprs)} FROM {_q(table)}").fetchone() if cols else ()

        columns: list[ColumnInfo] = []
        for i, (c, decl) in enumerate(cols):
            non_null, n_distinct, vmin, vmax, vavg = stats[i * 5 : i * 5 + 5]
            samples: list[str] = []
            dtype = "text"
            if is_numeric[c]:
                dtype = "integer" if "INT" in decl else "real"
            else:
                rows = conn.execute(
                    f"SELECT {_q(c)}, COUNT(*) AS n FROM {_q(table)} WHERE {_q(c)} IS NOT NULL "
                    f"GROUP BY {_q(c)} ORDER BY n DESC LIMIT 8"
                ).fetchall()
                samples = [str(r[0]) for r in rows]
                if samples and all(_ISO_DATE.match(s) for s in samples):
                    dtype = "date"
            null_pct = round(100.0 * (n_rows - non_null) / n_rows, 2) if n_rows else 0.0
            columns.append(
                ColumnInfo(
                    name=c,
                    dtype=dtype,
                    n_distinct=int(n_distinct or 0),
                    null_pct=null_pct,
                    min=vmin if not isinstance(vmin, bytes) else None,
                    max=vmax if not isinstance(vmax, bytes) else None,
                    mean=round(float(vavg), 4) if vavg is not None else None,
                    samples=samples,
                )
            )
        return TableInfo(name=table, n_rows=int(n_rows), columns=columns)

    def schema(self) -> list[TableInfo]:
        out: list[TableInfo] = []
        for t in self._meta.get("tables", []):
            cols = [ColumnInfo(**c) for c in t["columns"]]
            out.append(TableInfo(name=t["name"], n_rows=t["n_rows"], columns=cols))
        return out

    def table_names(self) -> list[str]:
        return [t.name for t in self.schema()]

    def schema_text(self) -> str:
        lines: list[str] = []
        for t in self.schema():
            lines.append(f"TABLE {t.name} ({t.n_rows:,} rows)")
            for c in t.columns:
                lines.append(f"  {c.name} {c.dtype.upper()}  -- {describe_column(c)}")
            lines.append("")
        return "\n".join(lines).strip()

    # -- querying --------------------------------------------------------------------
    def _readonly_connection(self) -> sqlite3.Connection:
        uri = self.db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.set_authorizer(
            lambda action, a1, a2, db, src: sqlite3.SQLITE_OK
            if action in _ALLOWED_ACTIONS
            else sqlite3.SQLITE_DENY
        )
        return conn

    def run_query(self, sql: str, row_limit: int = 500, timeout_s: int = 15) -> QueryResult:
        """Execute a (pre-validated) SELECT on a read-only connection with a time limit."""
        conn = self._readonly_connection()
        try:
            deadline = time.monotonic() + timeout_s
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
            cur = conn.execute(sql)
            columns = [d[0] for d in (cur.description or [])]
            fetched = cur.fetchmany(row_limit + 1)
            truncated = len(fetched) > row_limit
            rows = [[_clean_value(v) for v in row] for row in fetched[:row_limit]]
            return QueryResult(columns=columns, rows=rows, truncated=truncated)
        finally:
            conn.close()

    def read_table(self, table: str, limit: int | None = None) -> pd.DataFrame:
        if table not in self.table_names():
            raise ValueError(f"Unknown table {table!r}. Available: {', '.join(self.table_names())}")
        sql = f"SELECT * FROM {_q(table)}" + (f" LIMIT {int(limit)}" if limit else "")
        conn = self._readonly_connection()
        try:
            return pd.read_sql_query(sql, conn)
        finally:
            conn.close()

    def preview(self, table: str, n: int = 5) -> QueryResult:
        if table not in self.table_names():
            raise ValueError(f"Unknown table {table!r}.")
        return self.run_query(f"SELECT * FROM {_q(table)} LIMIT {int(n)}", row_limit=n)


def describe_column(c: ColumnInfo) -> str:
    bits: list[str] = []
    if c.dtype in {"integer", "real"} and c.min is not None:
        bits.append(f"range {c.min} to {c.max}")
        if c.mean is not None:
            bits.append(f"mean {c.mean}")
    elif c.dtype == "date" and c.min is not None:
        bits.append(f"dates {c.min} to {c.max} (ISO text; use date()/strftime())")
    elif c.samples:
        shown = ", ".join(c.samples[:6])
        more = "..." if c.n_distinct > 6 else ""
        bits.append(f"{c.n_distinct} distinct, e.g. {shown}{more}")
    if c.n_distinct and c.dtype not in {"text"}:
        bits.append(f"{c.n_distinct} distinct")
    if c.null_pct:
        bits.append(f"{c.null_pct}% null")
    return "; ".join(bits) if bits else "no data"
