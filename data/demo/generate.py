"""Makes the sample data. Every number here is made up.

`history()` gives one amount per day from 2023 up to any day, and `so_far()`
says how much of today has "come in" by now. The app calls both when
`data/raw/` is empty, so the sample always ends yesterday.
Running this file writes the same numbers to `oldweb.csv`.

The shape includes:
  * upward annual drift (~10% YoY growth)
  * weekly seasonality (Fri/Sat boost)
  * Ramadan ramp
  * Eid week spikes
  * mild noise

Run:
    python data/demo/generate.py

Deterministic — seed=42 — so re-running gives identical output and the repo
diff only grows by the new days.
"""

from __future__ import annotations

import csv
import random
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
OUT_PATH = HERE / "oldweb.csv"

START = date(2023, 1, 1)
AVERAGE_DONATION = 380  # EGP, made up like the rest

# Share of a day's donations that arrives in each hour, busiest after sunset
HOURS = [1, 1, 1, 1, 1, 2, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 6, 8, 10, 10, 8, 6, 3]

# Loose calendar for synthetic Ramadan + Eid Al-Adha windows (real dates
# shift each Gregorian year, but exact accuracy doesn't matter for fake data).
RAMADAN_RANGES = [
    (date(2023, 3, 22), date(2023, 4, 21)),
    (date(2024, 3, 10), date(2024, 4,  9)),
    (date(2025, 2, 28), date(2025, 3, 30)),
    (date(2026, 2, 17), date(2026, 3, 19)),
    (date(2027, 2,  8), date(2027, 3,  9)),
    (date(2028, 1, 28), date(2028, 2, 26)),
]
EID_ADHA_DAYS = {
    2023: date(2023, 6, 28),
    2024: date(2024, 6, 16),
    2025: date(2025, 6,  6),
    2026: date(2026, 5, 27),
    2027: date(2027, 5, 16),
    2028: date(2028, 5,  5),
}


def _in_ramadan(d: date) -> int:
    """Returns day-of-Ramadan 1..30, else 0."""
    for start, end in RAMADAN_RANGES:
        if start <= d <= end:
            return (d - start).days + 1
    return 0


def _eid_window_factor(d: date) -> float:
    """Returns a multiplier (1.0 baseline, up to ~6× on Eid eve)."""
    eid = EID_ADHA_DAYS.get(d.year)
    if eid is None:
        return 1.0
    delta = (d - eid).days
    # Pre-Adahi ramp (10 days before Eid): 1.0 → 2.2
    if -10 <= delta < 0:
        return 1.0 + (1.2 * (10 + delta) / 10)
    # Eid week (Day 1 .. Day 5): big spike, peaks at -1 and Day 1
    return {-1: 5.5, 0: 6.0, 1: 4.5, 2: 3.0, 3: 2.0, 4: 2.0}.get(delta, 1.0)


def daily_amount(d: date, rng: random.Random) -> int:
    """Build one day's synthetic donation total (EGP)."""
    # Year-over-year growth — 2023 baseline ~400k/day, drift +10%/year
    years_from_2023 = (d - date(2023, 1, 1)).days / 365.25
    base = 400_000 * (1.10 ** years_from_2023)

    # Day-of-week — Fri (4) and Sat (5) get a 25% boost
    if d.weekday() in (4, 5):
        base *= 1.25

    # Ramadan ramp — gentle increase across the month
    r_day = _in_ramadan(d)
    if r_day > 0:
        if r_day <= 10:
            base *= 1.0 + 0.4 * (r_day / 10)
        elif r_day <= 20:
            base *= 1.5
        else:
            base *= 1.5 + 0.8 * ((r_day - 20) / 10)
        # Laylat al-Qadr surge: night of the 27th
        if r_day == 27:
            base *= 1.8

    # Eid al-Adha window — pre-ramp + spike days
    base *= _eid_window_factor(d)

    # Mild gaussian noise (±15%)
    base *= 1.0 + rng.gauss(0, 0.15)

    return max(20_000, int(base))


def history(end: date) -> list[tuple[date, int]]:
    """One (day, amount) pair per day from START to `end`. Same numbers every time."""
    rng = random.Random(42)
    days = (START + timedelta(days=i) for i in range((end - START).days + 1))
    return [(d, daily_amount(d, rng)) for d in days]


def so_far(now: datetime) -> tuple[float, int]:
    """(EGP, donations) that today has collected by `now`. It grows all day and ends at the day's total."""
    total = history(now.date())[-1][1]
    done = sum(HOURS[: now.hour]) + HOURS[now.hour] * now.minute / 60
    amount = round(total * done / sum(HOURS))
    return float(amount), amount // AVERAGE_DONATION


def main() -> None:
    rows = [("date", "amount_egp")]
    rows += [(d.isoformat(), str(a)) for d, a in history(datetime.now().astimezone().date() - timedelta(days=1))]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerows(rows)

    n_rows = len(rows) - 1
    total = sum(int(r[1]) for r in rows[1:])
    print(f"Wrote {OUT_PATH}")
    print(f"  rows: {n_rows:,}  |  date range: {rows[1][0]} to {rows[-1][0]}")
    print(f"  total fake EGP: {total:,}")


if __name__ == "__main__":
    main()
