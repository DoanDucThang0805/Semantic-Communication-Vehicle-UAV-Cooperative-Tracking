from __future__ import annotations

from pathlib import Path
import os

import pandas as pd


def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        try:
            import fastparquet  # noqa: F401
        except ImportError:
            return False
    return True


def preferred_table_path(directory: Path, stem: str) -> Path:
    suffix = ".parquet" if parquet_available() else ".csv.gz"
    return Path(directory) / f"{stem}{suffix}"


def read_table(path: Path, string_columns: tuple[str, ...] = ()) -> pd.DataFrame:
    """Read CSV/CSV.GZ/Parquet without changing identifier columns."""
    path = Path(path)
    dtype = {column: str for column in string_columns}
    if path.suffix.lower() == ".parquet":
        table = pd.read_parquet(path)
        for column in string_columns:
            if column in table:
                table[column] = table[column].astype(str)
        return table
    return pd.read_csv(path, dtype=dtype)


def write_table(table: pd.DataFrame, path: Path) -> None:
    """Atomically write a table; Parquet is preferred for detector caches."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    if path.suffix.lower() == ".parquet":
        table.to_parquet(temporary, index=False)
    else:
        table.to_csv(temporary, index=False)
    os.replace(temporary, path)
