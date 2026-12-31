# Donations Forecast

[![CI](https://github.com/omarelweeshy/donations-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/omarelweeshy/donations-forecast/actions/workflows/ci.yml)

A proof of concept that predicts daily donations. It shows today's forecast, how the day is going, and how the year adds up. You can also upload your own file and get a forecast for it. The app is in Arabic and English.

![The Today page with the last 30 days and their forecast](docs/today.png)

**All data here is made up.** It comes from `data/demo/generate.py` and always runs up to yesterday. I built the first version for a charity.

## Pages

- **Today**: today's forecast, what came in so far, yesterday's result, the last 30 days and the year to date.
- **Assistant**: questions about the donations. It needs an OpenAI or Anthropic key. Without one, it shows ready answers.
- **Upload**: a CSV or Excel file goes in, and a forecast for up to a year comes out. It reads day-first dates, Arabic digits, "EGP" next to the amount, and files saved by Arabic Excel.

## Run it

You need Python 3.12 or newer.

```bash
git clone https://github.com/omarelweeshy/donations-forecast
cd donations-forecast
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
streamlit run Home.py
```

Open http://localhost:8501, or http://localhost:8501/?lang=en for English. The first page takes a few seconds while the model trains.

## How it works

- XGBoost learns from 25 features, such as past days, averages and the season. It trains again each day.
- Small steps on top adjust for Ramadan, Laylat al-Qadr and Eid al-Adha.
- The year is predicted by a second model that stops learning on 31 December. It never sees the days it is compared with.
- The range around a forecast is a 95% range, measured on days the model did not train on.
- "Expected by the end of the day" mixes the forecast with what already came in. The later it is, the more the day itself counts.

On the sample data, the days of 2026 were off by 18% on average. Repeating the same day of the week before would be off by 26%. 94% of the days landed inside the range.

### Your own file

- The page shows which columns it chose, how it read the dates, and how many rows it left out. You can change the columns.
- It needs at least 104 days: 30 to look back on, 60 to learn from and 14 to test itself.
- Before the real forecast, it predicts the last 14 days of your file without seeing them, up to three times. The error on the page comes from those days.
- The file stays in memory. It is never saved, and nothing in it is ever run as code.
- The AI can choose the columns for you. It gets the column names and a few dates and amounts. Names, phone numbers and ID numbers stay out.

```
Home.py         the frame around every page
views/          the pages
core/           data, files, features, model, forecast and the AI
utils/          charts, styles and the two languages
data/demo/      the sample data
tests/          the tests
```

## Your own data on every page

Put one of these in `data/raw/`, which is never committed:

- `old_website.xlsx` or `oldweb.csv`, with a `date` and an `amount_egp` column
- Or connect Metabase in `.env`. The app reads question 117, with the columns `date`, `status` and `final_amount_egp`.

## Settings

All of them are optional. Copy `.env.example` to `.env` first.

| Name | What it does |
|---|---|
| `METABASE_URL`, `METABASE_USERNAME`, `METABASE_PASSWORD` | Reads live donations from Metabase. The address has to use https. |
| `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` | Turns on the assistant and the column helper |
| `OPENAI_MODEL`, `ANTHROPIC_MODEL` | Uses another model than the built-in one |
| `ADMIN_PIN` | Shows the buttons that load the data and train again |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They run offline in about two minutes. They cover the file reader, the loader, both models, the forecast, the AI calls and every page in both languages.

## Limits

- It has only been measured on made-up data here, so these numbers say little about real donations.
- In Ramadan the forecast runs well above the sample.
- The Ramadan dates in `core/config.py` end in 2026. Add the next ones before each season.
- There is no login. Keep it on your own computer or behind one before you connect real data.
- It is not maintained as a product.

## License

[MIT](LICENSE). Built by [Omar Ashraf](https://github.com/omarelweeshy).
