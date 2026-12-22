# Donations Forecast

A proof of concept that predicts daily donations. You see today's forecast, how the day is going, and how the year adds up. You can also upload your own file and get a forecast for it.

**All data here is fake.** It comes from `data/demo/generate.py` and always runs up to yesterday. I built the first version for a charity. This copy keeps the code and has none of its numbers.

## Pages

- **Today**: today's forecast, what came in so far, yesterday's result, the last 30 days and the year to date.
- **Assistant**: ask about the donations. It needs an OpenAI or Anthropic key. Without one, it shows ready answers.
- **Upload**: add a CSV or Excel file, and it trains on your data and forecasts up to a year.

The app is in Arabic and English.

## Run it

```bash
git clone https://github.com/omarelweeshy/donations-forecast
cd donations-forecast
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
streamlit run Home.py
```

Open http://localhost:8501. The first start takes up to a minute while the model trains.

## How it works

- XGBoost learns from 30 features, such as past days, averages and the season.
- Extra steps adjust for Ramadan and Laylat al-Qadr.
- On the Upload page, the last 14 days are kept out of training. The error you see is measured on those days.
- The range around a forecast is a 95% band and never goes below zero.
- Uploaded files are treated as data only. The AI converter never runs code from them.

```
Home.py, pages/     the screens
core/               data, features, model and forecast
utils/              charts, styles and the two languages
data/demo/          the sample data
```

## Your own data

Put one of these in `data/raw/`, which is never committed:

- `old_website.xlsx` or `oldweb.csv`, with a `date` and an `amount_egp` column
- Or connect Metabase in `.env`

## Settings

All of them are optional. Copy `.env.example` to `.env` first.

| Name | What it does |
|---|---|
| `METABASE_URL`, `METABASE_USERNAME`, `METABASE_PASSWORD` | Reads live donations from Metabase |
| `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` | Turns on the assistant and the file converter |
| `ADMIN_PIN` | Shows the buttons that clear the cache and train again |

## Limits

- It has only been measured on fake data here, so there are no real accuracy numbers.
- It is not maintained as a product.

## License

[MIT](LICENSE). Built by [Omar Ashraf](https://github.com/omarelweeshy).
