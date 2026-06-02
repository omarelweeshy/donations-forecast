"""Synthetic donations history generator for the portfolio demo.

Produces `oldweb.csv` in this folder — a clean, realistic-looking but
entirely fake 3-year daily donations history. The app's data loader reads
from here when `data/raw/` is empty, so anyone cloning the repo can
`streamlit run Home.py` and see the dashboard with believable demo data.

The shape includes:
  * upward annual drift (~10% YoY growth)
  * weekly seasonality (Fri/Sat boost)
  * Ramadan ramp (March each year)
  * Eid week spikes
  * mild noise

Run:
    python data/demo/generate.py

Deterministic — seed=42 — so re-running gives identical output and the repo
diff stays clean.
"""

from __future__ import annotations

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path


HERE = Path(__file__).parent
OUT_PATH = HERE / "oldweb.csv"

# Span: 3 full years + current YTD
START = date(2023, 1, 1)
END   = date(2026, 6, 2)

# Loose calendar for synthetic Ramadan + Eid Al-Adha windows (real dates
# shift each Gregorian year, but exact accuracy doesn't matter for fake data).
RAMADAN_RANGES = [
    (date(2023, 3, 22), date(2023, 4, 21)),
    (date(2024, 3, 10), date(2024, 4,  9)),
    (date(2025, 2, 28), date(2025, 3, 30)),
    (date(2026, 2, 17), date(2026, 3, 19)),
]
EID_ADHA_DAYS = {
    2023: date(2023, 6, 28),
    2024: date(2024, 6, 16),
    2025: date(2025, 6,  6),
    2026: date(2026, 5, 27),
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
    if delta == -1:    return 5.5
    if delta == 0:     return 6.0
    if delta == 1:     return 4.5
    if delta == 2:     return 3.0
    if delta in (3, 4): return 2.0
    return 1.0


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


def main() -> None:
    rng = random.Random(42)
    rows = [("date", "amount_egp")]
    d = START
    while d <= END:
        rows.append((d.isoformat(), str(daily_amount(d, rng))))
        d += timedelta(days=1)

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
