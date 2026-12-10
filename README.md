# tap-sentistream

A [Singer](https://www.singer.io) tap for the SentiStream API, built with the [Meltano Tap SDK](https://sdk.meltano.com). It reads financial news and social sentiment into any Singer target.

The tap needs a SentiStream API key, which means a SentiStream account. The free plan costs nothing and includes 250 requests a month and 30 days of history.

## Streams

| Stream | Endpoint | What you get | Sync |
|---|---|---|---|
| `trending_tickers` | `GET /tickers/trending` | The entities with the most buzz: buzz score, sentiment, trend, mentions | Full snapshot per run, top 100 only |
| `market_sentiment` | `GET /market/sentiment` | The sentiment of the whole market, one record per platform | Full snapshot per run |
| `articles` | `POST /articles/search` | News articles for each symbol in `symbols`, with sentiment and the companies they mention | Incremental on `publishDate`, one bookmark per symbol |

The two snapshot streams add new rows on every run. They never update old ones, because the primary key contains the time of the run (`trending_tickers`) or the end of the period (`market_sentiment`).

Signals in the data are descriptive (bullish, bearish, neutral, hot). The API never returns buy, sell or hold recommendations.

## Install

The tap needs Python 3.10 or newer. Install it with pipx or with uv:

```bash
pipx install tap-sentistream
uv tool install tap-sentistream
```

You need only one of the two commands.

To use the tap with Meltano, add it as a custom extractor:

```bash
meltano add --custom extractor tap-sentistream
```

Meltano then asks for the details of the plugin. Answer `tap_sentistream` for the namespace, `tap-sentistream` for `pip_url` and for the executable, and `state,catalog,discover,about,stream-maps,structured-logging` for the capabilities. The [`meltano.yml`](https://github.com/sentistream-dev/tap-sentistream/blob/main/meltano.yml) in this repository lists every setting of the tap. Copy its `settings` list into your own `meltano.yml`, so that `meltano config tap-sentistream set --interactive` offers them.

## Configure

Create an API key on your SentiStream account page. It looks like `LSP-` followed by an upper-case UUID, and the page shows it once.

| Setting | Default | Meaning |
|---|---|---|
| `api_key` | none, required | Your API key. It is sent in the `X-API-Key` header and nowhere else. Environment variable: `TAP_SENTISTREAM_API_KEY`. |
| `base_url` | `https://api.sentistream.dev/v1` | The API root. It must start with `https://`. Plain `http://` works only for `localhost`, `127.0.0.1` and `[::1]`. |
| `platform` | `all` | One of `reddit`, `x`, `bluesky`, `news`, `polymarket`, `youtube`, `all`. Used by `trending_tickers` and `market_sentiment`. |
| `window` | `24h` | `1h`, `4h` or `24h`. Used by `trending_tickers` and `market_sentiment`. |
| `asset_type` | `stock,etf` | A comma-separated list of `stock`, `etf`, `crypto` and `commodity`. Used by `trending_tickers` and `market_sentiment`. |
| `symbols` | none | The symbols for the `articles` stream, for example `["AAPL", "SAP.DE"]`. Without symbols the stream reads nothing and logs one warning. |
| `start_date` | none | The earliest `publishDate` for the `articles` stream, as an ISO 8601 timestamp. |

With Meltano:

```bash
meltano config tap-sentistream set --interactive
meltano config tap-sentistream test
meltano run tap-sentistream target-jsonl
```

To see every setting and capability, run `tap-sentistream --about`.

## Good to know

### Symbols

`ticker:SAP` matches every company with that symbol. For a stock outside the US, add the exchange, as in `SAP.DE`.

### The first run of `articles`

Without `start_date` or a bookmark the API returns the last 7 days. The API refuses periods over 365 days, so the tap cuts an older start to 363 days. A start before the first day of data moves to that day, because no records exist before it. If your plan has less history, the tap asks once more from the oldest day the plan allows. Each of these moves happens at most once per symbol and run, and one warning names them all. If the API refuses the moved start again, the run stops with an error.

### Limits

Every request counts against your plan's monthly quota. On a `429` the tap waits as the API asks, at most 120 seconds, and gives up after five tries. When the monthly quota is used up, it stops at once and says when the quota resets. If your plan doesn't include a feature (`forbidden_plan`), the tap skips that stream, logs a warning, and carries on with the others.

### Your key

The tap doesn't follow redirects, refuses a `base_url` without `https://`, and removes the key from any error message that echoes it.

## Terms of use

Commercial use of the data is allowed only on the plans that include it, according to the pricing page. You may not resell the data as a data product or pass the API through. If you show headlines to others, name the source and link to it: every article has `source` and `link` fields. Read the SentiStream terms of use before you build on the data.

## Development

```bash
uv sync --all-groups
uv run pytest
uv run ruff check .
uv run mypy .
```

The tests use mocked responses and need no key. `uv run pytest --clock 2028-06-01T00:00:00Z` runs them with the clock set to another day.

## License

Apache-2.0. See `LICENSE`.
