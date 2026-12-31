"""Reads a donations file the way people really save them.

Handles day-first dates, Arabic digits and month names, thousands commas,
"EGP" or "ج.م" next to the amount, Windows-1256 files from Arabic Excel, and a
title line above the header. Nothing here touches the network or the screen.
"""

from __future__ import annotations

import csv
import re
import zipfile
from dataclasses import dataclass
from io import BytesIO, StringIO

import pandas as pd

from . import config

HEADER_ROWS_TO_TRY = 10
MAX_UNZIPPED_BYTES = 300 * 1024 * 1024
UNNAMED = "Column"

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬،", "01234567890123456789.,,")
_MONTHS = {
    "يناير": "January", "فبراير": "February", "مارس": "March", "أبريل": "April", "ابريل": "April",
    "إبريل": "April", "مايو": "May", "يونيو": "June", "يونية": "June", "يونيه": "June",
    "يوليو": "July", "يولية": "July", "يوليه": "July", "أغسطس": "August", "اغسطس": "August",
    "سبتمبر": "September", "أكتوبر": "October", "اكتوبر": "October", "نوفمبر": "November",
    "ديسمبر": "December",
}
_CURRENCY = re.compile(r"(ج\s*\.?\s*م|جنيهات|جنيه[ًا]*|جم|egp|l\s*\.?\s*e|e£|£e?|\$)\.?", re.IGNORECASE)
_NUMERIC_DATE = re.compile(r"^(\d{1,2})[/.\-\s](\d{1,2})[/.\-\s](\d{4}|\d{2})(?!\d)")
_OFFSET = re.compile(r"\d[T ]\d{2}:\d{2}.*(?:Z|[+-]\d{2}:?\d{2})$")

_DATE_WORDS = re.compile(r"date|تاريخ|datum|يوم|\bday\b|created|timestamp|time|period|الفترة", re.IGNORECASE)
_AMOUNT_WORDS = re.compile(r"amount|مبلغ|قيمة|egp|value|total|[إا]جمالي|\bamt\b|ج\.م|جنيه|sum", re.IGNORECASE)
_WEAK_AMOUNT_WORDS = re.compile(r"donation|تبرع|money|paid|net|gross", re.IGNORECASE)
_NOT_AMOUNT_WORDS = re.compile(
    r"\bid\b|\bno\b|number|\bnum\b|#|code|phone|mobile|count|\bqty\b|quantity|\byear\b|\bmonth\b|\bage\b|"
    r"receipt|رقم|كود|هاتف|موبايل|تليفون|عدد|سنة|شهر|ايصال|إيصال",
    re.IGNORECASE,
)


class UnreadableFile(ValueError):
    """The file cannot be opened as a table. The message is a wording key."""


@dataclass
class Cleaned:
    rows: pd.DataFrame          # date, amount
    total: int                  # rows that had anything in them
    bad_dates: int
    bad_amounts: int
    not_positive: int
    day_first: bool | None      # None when the dates left no doubt


# ---------------------------------------------------------------------------
# Opening the file
# ---------------------------------------------------------------------------
def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1256", errors="replace")


def _csv_rows(text: str) -> list[list[str]]:
    sample = [line for line in text.splitlines()[:60] if line.strip()]
    counts = {sep: sorted(line.count(sep) for line in sample)[len(sample) // 2] if sample else 0 for sep in ";\t|,"}
    candidates = [sep for sep, n in counts.items() if n] or [","]
    for sep in candidates:
        rows = [r for r in csv.reader(sample, delimiter=sep) if any(c.strip() for c in r)]
        if all(guess_columns(_with_header(rows))):
            break
    else:
        sep = max(candidates, key=lambda s: counts.get(s, 0))
    return [r for r in csv.reader(StringIO(text), delimiter=sep) if any(c.strip() for c in r)]


def _with_header(rows: list[list]) -> pd.DataFrame:
    """Finds the header line. Reports often start with a title or two, and some files have no header."""
    if not rows:
        return pd.DataFrame()
    width = max(len(r) for r in rows)
    rows = [list(r) + [None] * (width - len(r)) for r in rows]

    def table(header: int) -> pd.DataFrame:
        names: list[str] = []
        for i, cell in enumerate(rows[header] if header >= 0 else [None] * width):
            name = str(cell).strip() if cell is not None and str(cell).strip() not in ("", "nan") else f"{UNNAMED} {i + 1}"
            names.append(f"{name} ({i + 1})" if name in names else name)
        return pd.DataFrame(rows[header + 1:], columns=names)

    for header in range(min(HEADER_ROWS_TO_TRY, len(rows) - 1)):
        found = table(header)
        date_col, amount_col = guess_columns(found)
        if not date_col or not amount_col or date_col.startswith(UNNAMED) or amount_col.startswith(UNNAMED):
            continue  # a title above the header leaves the other columns without a name
        if parse_dates(pd.Series([date_col]))[0].notna()[0] and parse_amounts(pd.Series([amount_col])).notna()[0]:
            return table(-1)  # the first line is already data
        return found
    return table(0)


def read_table(name: str, data: bytes) -> pd.DataFrame:
    """The table inside a CSV or Excel file, with the right header line."""
    if not data:
        raise UnreadableFile("upload_empty")
    if name.lower().endswith((".xlsx", ".xlsm")) or data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(BytesIO(data)) as z:
                if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED_BYTES:
                    raise UnreadableFile("upload_too_large")
            sheets = pd.read_excel(BytesIO(data), sheet_name=None, header=None, dtype=object)
        except UnreadableFile:
            raise
        except Exception as e:
            raise UnreadableFile("upload_unreadable") from e
        tables = []
        for sheet in sheets.values():
            sheet = sheet.dropna(how="all").dropna(how="all", axis=1)
            tables.append(_with_header(sheet.astype(object).where(sheet.notna(), None).values.tolist()))
        good = [t for t in tables if all(guess_columns(t))]
        best = good[0] if good else max(tables, key=lambda t: t.size, default=pd.DataFrame())
    else:
        if b"\x00" in data[:2000] and data[:2] not in (b"\xff\xfe", b"\xfe\xff"):
            raise UnreadableFile("upload_unreadable")
        best = _with_header(_csv_rows(_decode(data)))
    if best.empty:
        raise UnreadableFile("upload_empty")
    return best


# ---------------------------------------------------------------------------
# Dates and amounts
# ---------------------------------------------------------------------------
def _text(s: pd.Series) -> pd.Series:
    return s.map(lambda v: "" if v is None or v is pd.NaT or v != v else str(v).strip().translate(_DIGITS))


def _real(days: pd.Series) -> pd.Series:
    """Drops years nobody means, such as 0100 from an amount of 100, which pandas cannot store."""
    return days.where((days.dt.year >= 1900) & (days.dt.year <= 2200)).astype("datetime64[ns]")


def parse_dates(s: pd.Series, day_first: bool | None = None) -> tuple[pd.Series, bool | None]:
    """Whole days, plus which order 03/04/2026 was read in (None when it never came up).

    One order is used for the whole column. A file that has 13/04 somewhere is
    day first everywhere, so 03/04 in the same file is 3 April and not 4 March.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        plain = s.dt.tz_convert(config.CAIRO_TZ).dt.tz_localize(None) if s.dt.tz is not None else s
        return _real(plain).dt.normalize(), None

    text = _text(s)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    # Excel stores a date as a number of days, and some systems write 20260131
    serial = text.str.fullmatch(r"\d{5}(\.\d+)?")
    out[serial] = _real(pd.to_datetime(text[serial].astype(float), unit="D", origin="1899-12-30"))
    compact = text.str.fullmatch(r"(19|20)\d{6}")
    out[compact] = _real(pd.to_datetime(text[compact], format="%Y%m%d", errors="coerce"))

    numeric = text.str.extract(_NUMERIC_DATE)
    has = numeric[0].notna() & ~compact
    if has.any():
        a, b, year = (numeric.loc[has, i].astype(int) for i in range(3))
        if day_first is None:
            day_first = bool((a > 12).sum() >= (b > 12).sum())
        year = year.where(year > 99, year + 2000)
        parts = {"year": year, "month": b if day_first else a, "day": a if day_first else b}
        out[has] = _real(pd.to_datetime(pd.DataFrame(parts), errors="coerce"))
        certain = bool(((a > 12) | (b > 12)).any())
        order = None if certain else day_first
    else:
        order = None

    rest = ~(serial | compact | has) & (text != "")
    if rest.any():
        words = text[rest]
        for arabic, english in _MONTHS.items():
            words = words.str.replace(arabic, english, regex=False)
        with_offset = words.str.contains(_OFFSET.pattern, regex=True)
        plain = pd.to_datetime(words[~with_offset], errors="coerce", format="mixed", dayfirst=bool(day_first))
        out.loc[plain.index] = _real(plain)
        moments = pd.to_datetime(words[with_offset], errors="coerce", format="mixed", utc=True)
        out.loc[moments.index] = _real(moments.dt.tz_convert(config.CAIRO_TZ).dt.tz_localize(None))
    return out.dt.normalize(), order


def parse_amounts(s: pd.Series) -> pd.Series:
    """Numbers out of "1,200", "EGP 1,200.50", "١٬٢٠٠ ج.م", "(500)" and "1200,50"."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float)
    text = _text(s).str.replace(_CURRENCY, "", regex=True).str.replace(r"[\s\u00a0']", "", regex=True)
    negative = text.str.fullmatch(r"\(.*\)|-.*|.*-")
    text = text.str.strip("()-+").str.rstrip(".")
    commas = text[text.str.contains(",", regex=False)]
    if len(commas) and commas.str.fullmatch(r"(\d{1,3}(\.\d{3})+|\d+),\d{1,2}").all():
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)  # 1.200,50
    else:
        text = text.str.replace(",", "", regex=False)
    numbers = pd.to_numeric(text.where(text.str.fullmatch(r"\d*\.?\d+(e\+?\d+)?", case=False)), errors="coerce")
    return numbers.where(~negative.fillna(False).astype(bool), -numbers).astype(float)


def guess_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """(date column, amount column). Either is None when nothing fits."""
    if df is None or df.empty:
        return None, None
    dates: dict[str, float] = {}
    amounts: dict[str, float] = {}
    for col in df.columns:
        values = df[col]
        filled = values[_text(values) != ""].head(200)
        if filled.empty:
            continue
        name = re.sub(r"[_\-.]+", " ", str(col))
        days = parse_dates(filled)[0]
        date_share = float(days.between("2000-01-01", config.cairo_today() + pd.Timedelta(days=366)).mean())
        numbers = parse_amounts(filled)
        amount_share = float((numbers > 0).mean())
        looks_numeric = float(numbers.notna().mean()) > 0.9
        named_date = bool(_DATE_WORDS.search(name))
        # A plain number is only a date when the header says so
        if date_share >= 0.5 and (named_date or not looks_numeric):
            dates[col] = date_share + (1.0 if named_date else 0.0)
        if amount_share >= 0.5:
            score = amount_share
            score += 1.0 if _AMOUNT_WORDS.search(name) else 0.5 if _WEAK_AMOUNT_WORDS.search(name) else 0.0
            score -= 1.5 if _NOT_AMOUNT_WORDS.search(name) or named_date else 0.0
            amounts[col] = score
    date_col = max(dates, key=dates.get) if dates else None
    amounts.pop(date_col, None)
    amount_col = max(amounts, key=amounts.get) if amounts else None
    return date_col, amount_col if amount_col is not None and amounts[amount_col] > 0 else None


def clean(df: pd.DataFrame, date_col: str, amount_col: str, *, day_first: bool | None = None,
          multiply_by: float = 1.0) -> Cleaned:
    """Two clean columns, and a count of everything that was left out."""
    used = df[(_text(df[date_col]) != "") | (_text(df[amount_col]) != "")]
    days, order = parse_dates(used[date_col], day_first)
    # One typing mistake such as 2206 would otherwise add 180 empty years
    days = days.where(days.between(pd.Timestamp("2000-01-01"), config.cairo_today()))
    amounts = parse_amounts(used[amount_col]) * multiply_by
    good_date, good_amount = days.notna(), amounts.notna()
    keep = good_date & good_amount & (amounts > 0)
    rows = pd.DataFrame({"date": days[keep], "amount": amounts[keep]}).reset_index(drop=True)
    return Cleaned(
        rows=rows,
        total=len(used),
        bad_dates=int((~good_date).sum()),
        bad_amounts=int((good_date & ~good_amount).sum()),
        not_positive=int((good_date & good_amount & (amounts <= 0)).sum()),
        day_first=order,
    )


def to_daily(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per day with no holes. Today is left out, because it is not over yet."""
    rows = rows[rows["date"] < config.cairo_today()]
    if rows.empty:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), config.TARGET_RAW: pd.Series(dtype=float)})
    daily = rows.groupby("date")["amount"].sum()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0.0)
    return daily.rename_axis("date").rename(config.TARGET_RAW).reset_index()
