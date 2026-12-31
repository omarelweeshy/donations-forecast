"""Files the way people really save them."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import pytest

from core import config
from core.tables import UnreadableFile, clean, guess_columns, parse_amounts, parse_dates, read_table, to_daily


def days(values, **kw) -> list[str]:
    parsed, _ = parse_dates(pd.Series(values), **kw)
    return [d.strftime("%Y-%m-%d") if pd.notna(d) else "-" for d in parsed]


@pytest.mark.parametrize(("text", "amount"), [
    ("1200", 1200), ("1,200", 1200), ("1,200.50", 1200.5), ("EGP 1,200", 1200), ("1200 EGP", 1200), ("1 200", 1200),
    ("١٬٢٠٠ ج.م", 1200), ("١٢٠٠٫٥", 1200.5), ("1200 جنيه", 1200), ("1200 جنيهًا", 1200), ("L.E. 300", 300), ("EGP.500", 500),
    ("(500)", -500), ("-500", -500), ("500-", -500), ("1.5e3", 1500), ("0", 0), (".5", 0.5),
])
def test_amounts_people_type(text, amount):
    assert parse_amounts(pd.Series([text]))[0] == amount


@pytest.mark.parametrize("text", ["", "abc", "12 or 13", "n/a", "2026-01-05", "1200x", None, "--"])
def test_text_is_not_an_amount(text):
    assert pd.isna(parse_amounts(pd.Series([text], dtype=object))[0])


def test_comma_as_decimal_mark_is_read_for_the_whole_column():
    assert parse_amounts(pd.Series(["1200,50", "15,5", "1.300,25"])).tolist() == [1200.5, 15.5, 1300.25]
    assert parse_amounts(pd.Series(["1,200", "15,500", "300"])).tolist() == [1200, 15500, 300]


def test_one_order_is_used_for_the_whole_column():
    # 13/04 can only be day first, so 03/04 in the same file is 3 April too
    assert days(["13/04/2026", "03/04/2026"]) == ["2026-04-13", "2026-04-03"]
    assert days(["04/13/2026", "04/03/2026"]) == ["2026-04-13", "2026-04-03"]


def test_a_file_that_leaves_doubt_says_so():
    parsed, order = parse_dates(pd.Series(["03/04/2026", "05/04/2026"]))
    assert order is True and parsed[0] == pd.Timestamp("2026-04-03")
    assert days(["03/04/2026"], day_first=False) == ["2026-03-04"]
    assert parse_dates(pd.Series(["13/04/2026", "03/04/2026"]))[1] is None
    assert parse_dates(pd.Series(["2026-04-03"]))[1] is None


@pytest.mark.parametrize(("text", "day"), [
    ("2026-04-03", "2026-04-03"), ("2026/4/3", "2026-04-03"), ("3-4-26", "2026-04-03"), ("3.4.2026", "2026-04-03"),
    ("20260403", "2026-04-03"), ("46115", "2026-04-03"), ("3 Apr 2026", "2026-04-03"), ("٣ أبريل ٢٠٢٦", "2026-04-03"),
    ("٠٣/٠٤/٢٠٢٦", "2026-04-03"), ("03/04/2026 23:15", "2026-04-03"), ("2026-04-03 23:15:00", "2026-04-03"),
    ("2026-04-03T22:30:00Z", "2026-04-04"),        # already the 4th in Cairo
    ("2026-04-03T22:30:00+02:00", "2026-04-03"), ("31/02/2026", "-"), ("soon", "-"), ("", "-"),
])
def test_dates_people_type(text, day):
    assert days([text]) == [day]


def test_excel_dates_and_time_zones():
    assert days(pd.to_datetime(["2026-04-03 10:00"])) == ["2026-04-03"]
    assert days(pd.to_datetime(["2026-04-03 22:30"]).tz_localize("UTC")) == ["2026-04-04"]


CSV = "date,amount\n2026-01-01,100\n2026-01-02,200\n"


@pytest.mark.parametrize(("data", "why"), [
    (CSV.encode(), "plain"), (CSV.encode("utf-8-sig"), "with a mark at the start"), (CSV.encode("utf-16"), "UTF-16"),
    (CSV.replace(",", ";").encode(), "semicolons"), (CSV.replace(",", "\t").encode(), "tabs"),
    (("Donations report\nMade on 2026-02-01\n\n" + CSV).encode(), "a title above the header"),
    (CSV.replace("\n", "\r\n").encode(), "Windows line ends"),
])
def test_csv_files(data, why):
    table = read_table("x.csv", data)
    assert guess_columns(table) == ("date", "amount"), why
    assert clean(table, "date", "amount").rows["amount"].tolist() == [100, 200]


def test_a_file_without_a_header_keeps_its_first_day():
    table = read_table("x.csv", b"2026-01-01,100\n2026-01-02,200\n")
    date_col, amount_col = guess_columns(table)
    assert clean(table, date_col, amount_col).rows["amount"].tolist() == [100, 200]


def test_arabic_windows_file():
    table = read_table("x.csv", "التاريخ,المبلغ\n01/02/2026,\"1,500\"\n02/02/2026,300\n".encode("cp1256"))
    assert guess_columns(table) == ("التاريخ", "المبلغ")
    assert clean(table, "التاريخ", "المبلغ").rows["amount"].sum() == 1800


def test_the_id_and_phone_are_not_the_amount():
    table = read_table("x.csv", b"Donation ID,Phone,Created at,Donation\n9001,01001234567,2026-01-05,150\n"
                                b"9002,01001234568,2026-01-06,250\n")
    assert guess_columns(table) == ("Created at", "Donation")


def test_excel_picks_the_sheet_that_has_the_data():
    out = BytesIO()
    with pd.ExcelWriter(out) as book:
        pd.DataFrame({"note": ["hello"]}).to_excel(book, sheet_name="About", index=False)
        pd.DataFrame({"Day": pd.to_datetime(["2026-01-01", "2026-01-02"]), "Total EGP": [10, 20]}).to_excel(
            book, sheet_name="Data", index=False, startrow=3)
    table = read_table("report.xlsx", out.getvalue())
    assert guess_columns(table) == ("Day", "Total EGP")
    assert clean(table, "Day", "Total EGP").rows["date"].tolist() == list(pd.to_datetime(["2026-01-01", "2026-01-02"]))


@pytest.mark.parametrize(("name", "data", "why"), [
    ("x.csv", b"", "upload_empty"), ("x.csv", b"date,amount\n", "upload_empty"),
    ("x.csv", b"\x00\x01\x02" * 50, "upload_unreadable"),
    ("x.xlsx", b"not a workbook", "upload_unreadable"), ("x.xlsx", b"PK\x03\x04broken", "upload_unreadable"),
])
def test_files_that_cannot_be_opened(name, data, why):
    with pytest.raises(UnreadableFile, match=why):
        read_table(name, data)


def test_a_zip_bomb_is_refused(monkeypatch):
    monkeypatch.setattr("core.tables.MAX_UNZIPPED_BYTES", 1000)
    out = BytesIO()
    pd.DataFrame({"date": ["2026-01-01"] * 500, "amount": [1] * 500}).to_excel(out, index=False)
    with pytest.raises(UnreadableFile, match="upload_too_large"):
        read_table("x.xlsx", out.getvalue())


def test_clean_counts_everything_it_leaves_out():
    table = pd.DataFrame({"d": ["2026-01-01", "soon", "2206-01-01", "2026-01-02", "2026-01-03", "", "2026-01-04"],
                          "a": ["100", "50", "50", "abc", "-5", "", "0"]})
    result = clean(table, "d", "a", multiply_by=1000)
    assert result.rows["amount"].tolist() == [100_000]
    assert (result.total, result.bad_dates, result.bad_amounts, result.not_positive) == (6, 2, 1, 2)


def test_daily_has_no_holes_and_leaves_today_out():
    rows = pd.DataFrame({"date": pd.to_datetime(["2026-12-27", "2026-12-27", "2026-12-30", "2026-12-31"]),
                         "amount": [1.0, 2.0, 5.0, 9.0]})
    daily = to_daily(rows)
    assert daily["date"].dt.strftime("%d").tolist() == ["27", "28", "29", "30"]
    assert daily[config.TARGET_RAW].tolist() == [3, 0, 0, 5]
    assert to_daily(rows.tail(1)).empty
