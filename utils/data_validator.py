"""Upload data validator — heuristic + optional Claude assist.

Two entry points:

    detect_columns(df, *, want=("date","amount"))
        Heuristic pass over column names + dtypes. Returns ColumnMapping with
        confidence + reason. Never calls the network.

    validate_and_clean(df, *, want=("date","amount"), use_claude=True)
        Runs the heuristic; if confidence is low and an Anthropic key is set,
        asks Claude to suggest a mapping + cleaning steps. Returns
        ValidationResult with the cleaned frame, mapping, issues, and any
        Claude rationale.

Both are pure data — they do NOT call st.* — so they can be tested in CLI
and reused by pages 7 and 11.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from core import config


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class ColumnMapping:
    date_col: Optional[str] = None
    amount_col: Optional[str] = None
    confidence: float = 0.0          # 0..1
    reason: str = ""
    source: str = "heuristic"        # "heuristic" or "claude"


@dataclass
class ValidationResult:
    ok: bool
    df_clean: pd.DataFrame
    mapping: ColumnMapping
    issues: list[str] = field(default_factory=list)
    actions_taken: list[str] = field(default_factory=list)
    claude_rationale: str = ""


# ---------------------------------------------------------------------------
# Heuristic detection
# ---------------------------------------------------------------------------
_DATE_HINTS = (
    "date", "تاريخ", "datum", "day", "يوم", "created", "timestamp",
    "donation_date", "transaction_date",
)
_AMOUNT_HINTS = (
    "amount", "مبلغ", "egp", "value", "qima", "قيمة", "total",
    "amt", "donation", "تبرع", "money", "ج.م",
)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9؀-ۿ]", "", str(s).lower())


def _parse_datetime_safe(series: pd.Series) -> float:
    """Return fraction of values that parse as a datetime (0..1)."""
    if series.empty:
        return 0.0
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def _parse_numeric_safe(series: pd.Series) -> float:
    """Return fraction of values that parse as a positive number."""
    if series.empty:
        return 0.0
    if series.dtype.kind in "biufc":
        nums = pd.to_numeric(series, errors="coerce")
    else:
        cleaned = (series.astype(str)
                          .str.replace(",", "", regex=False)
                          .str.replace("$", "", regex=False)
                          .str.replace("EGP", "", regex=False)
                          .str.replace("ج.م", "", regex=False)
                          .str.strip())
        nums = pd.to_numeric(cleaned, errors="coerce")
    valid = nums.notna() & (nums > 0)
    return float(valid.mean())


def detect_columns(df: pd.DataFrame, want: Iterable[str] = ("date", "amount")) -> ColumnMapping:
    """Heuristic: best date column + best amount column."""
    if df is None or df.empty:
        return ColumnMapping(reason="empty dataframe")

    want = list(want)
    cols = list(df.columns)
    norm_cols = {c: _norm(c) for c in cols}

    # Score each column for each role
    date_scores: dict[str, float] = {}
    amount_scores: dict[str, float] = {}
    for c in cols:
        nm = norm_cols[c]
        parse_frac_d = _parse_datetime_safe(df[c].head(100))
        parse_frac_n = _parse_numeric_safe(df[c].head(100))

        name_hit_d = max((1.0 if h in nm else 0.0) for h in _DATE_HINTS)
        name_hit_n = max((1.0 if h in nm else 0.0) for h in _AMOUNT_HINTS)

        date_scores[c] = 0.6 * parse_frac_d + 0.4 * name_hit_d
        amount_scores[c] = 0.6 * parse_frac_n + 0.4 * name_hit_n

    # Pick top-1 per role, but date wins ties over amount for the same column
    date_col = max(date_scores, key=date_scores.get) if date_scores else None
    if date_col is not None and date_scores[date_col] < 0.3:
        date_col = None

    amount_candidates = [c for c in cols if c != date_col]
    amount_col = (max(amount_candidates, key=lambda c: amount_scores[c])
                  if amount_candidates else None)
    if amount_col is not None and amount_scores[amount_col] < 0.3:
        amount_col = None

    confidence = min(
        date_scores.get(date_col, 0.0) if date_col else 0.0,
        amount_scores.get(amount_col, 0.0) if amount_col else 0.0,
    )
    reason = (f"date='{date_col}' (score {date_scores.get(date_col, 0):.2f}) "
              f"+ amount='{amount_col}' (score {amount_scores.get(amount_col, 0):.2f})")
    return ColumnMapping(date_col=date_col, amount_col=amount_col,
                         confidence=confidence, reason=reason,
                         source="heuristic")


# ---------------------------------------------------------------------------
# Claude-assisted detection
# ---------------------------------------------------------------------------
def _claude_suggest_mapping(df: pd.DataFrame, want: list[str]) -> Optional[dict]:
    """Ask Claude to map columns + suggest cleaning. Returns dict or None."""
    api_key = config.get_anthropic_key()
    if not api_key:
        return None
    try:
        from anthropic import Anthropic
    except Exception:
        return None

    sample = df.head(15).to_csv(index=False)
    schema = {c: str(df[c].dtype) for c in df.columns}
    prompt = f"""You will receive a small CSV preview and a list of target roles.
Identify which column corresponds to each role, and list cleaning steps if needed.

TARGET ROLES (always required):
  - date   : the calendar date of the donation
  - amount : the EGP amount of the donation (positive number)

CSV PREVIEW (first 15 rows):
{sample}

COLUMN DTYPES:
{json.dumps(schema, indent=2)}

Reply with ONLY a JSON object of this exact shape (no prose, no markdown fences):
{{
  "date_col":   "<column name from the CSV>" or null,
  "amount_col": "<column name from the CSV>" or null,
  "issues":     ["short bullet of any problem you see"],
  "cleaning":   ["short bullet of recommended cleaning, e.g. 'strip commas from amount'"],
  "confidence": 0.0 to 1.0,
  "rationale":  "one or two sentences explaining the choice"
}}"""

    try:
        client = Anthropic(api_key=api_key)
        resp = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )
        txt = "".join(b.text for b in resp.content if hasattr(b, "text"))
        # Strip code fences if present
        txt = re.sub(r"```(?:json)?", "", txt).replace("```", "").strip()
        return json.loads(txt)
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Cleaner — coerce values once a mapping is chosen
# ---------------------------------------------------------------------------
def coerce_clean(df: pd.DataFrame, mapping: ColumnMapping) -> tuple[pd.DataFrame, list[str]]:
    """Return (clean_df, actions). clean_df has columns date(Timestamp) + amount(float)."""
    actions: list[str] = []
    if not mapping.date_col or not mapping.amount_col:
        return pd.DataFrame(), ["no valid mapping — date or amount column missing"]

    out = df[[mapping.date_col, mapping.amount_col]].copy()
    out.columns = ["date", "amount"]

    # Strip whitespace from string-like columns
    if out["date"].dtype == object:
        before = len(out)
        out["date"] = out["date"].astype(str).str.strip()
        actions.append("Stripped whitespace from date strings.")

    # Parse date
    out["date"] = pd.to_datetime(out["date"], errors="coerce", format="mixed")
    bad_dates = out["date"].isna().sum()
    if bad_dates:
        actions.append(f"Dropped {bad_dates} rows with unparseable dates.")
        out = out.dropna(subset=["date"])

    # Clean amount strings (commas, currency markers)
    if out["amount"].dtype == object:
        out["amount"] = (out["amount"].astype(str)
                                       .str.replace(",", "", regex=False)
                                       .str.replace("$", "", regex=False)
                                       .str.replace("EGP", "", regex=False)
                                       .str.replace("ج.م", "", regex=False)
                                       .str.strip())
        actions.append("Stripped currency markers + commas from amount.")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    bad_amts = out["amount"].isna().sum()
    if bad_amts:
        actions.append(f"Dropped {bad_amts} rows with unparseable amounts.")
        out = out.dropna(subset=["amount"])

    # Drop non-positive
    neg = (out["amount"] <= 0).sum()
    if neg:
        actions.append(f"Dropped {neg} rows with non-positive amounts.")
        out = out[out["amount"] > 0]

    out = out.reset_index(drop=True)
    actions.append(f"Final clean rows: {len(out):,}")
    return out, actions


# ---------------------------------------------------------------------------
# Public orchestrator
# ---------------------------------------------------------------------------
def validate_and_clean(
    df: pd.DataFrame,
    *,
    want: Iterable[str] = ("date", "amount"),
    use_claude: bool = True,
    claude_threshold: float = 0.55,
) -> ValidationResult:
    """Full pipeline: heuristic → optional Claude fallback → coerce/clean.

    use_claude: if True and ANTHROPIC_API_KEY is set, fall back to Claude when
        heuristic confidence < claude_threshold.
    """
    if df is None or df.empty:
        return ValidationResult(
            ok=False, df_clean=pd.DataFrame(),
            mapping=ColumnMapping(reason="empty input"),
            issues=["No rows in the uploaded file."],
        )

    mapping = detect_columns(df, want=want)
    claude_rationale = ""

    if use_claude and mapping.confidence < claude_threshold:
        suggestion = _claude_suggest_mapping(df, list(want))
        if suggestion and "error" not in suggestion:
            dc = suggestion.get("date_col")
            ac = suggestion.get("amount_col")
            # Validate that suggested columns exist in the frame
            if dc in df.columns and ac in df.columns:
                mapping = ColumnMapping(
                    date_col=dc,
                    amount_col=ac,
                    confidence=float(suggestion.get("confidence", 0.75)),
                    reason="Claude-assisted mapping",
                    source="claude",
                )
                claude_rationale = suggestion.get("rationale", "")

    clean_df, actions = coerce_clean(df, mapping)
    issues = []
    if clean_df.empty:
        issues.append("After cleaning, no rows remained.")
    if mapping.date_col is None:
        issues.append("Could not identify a date column.")
    if mapping.amount_col is None:
        issues.append("Could not identify an amount column.")

    return ValidationResult(
        ok=bool(not issues and not clean_df.empty),
        df_clean=clean_df,
        mapping=mapping,
        issues=issues,
        actions_taken=actions,
        claude_rationale=claude_rationale,
    )
