"""Sequential Task Agent - Investment Analyst (Flask + Groq + yfinance)."""
import os, json, math, uuid
import numpy as np, pandas as pd, yfinance as yf
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from groq import Groq

load_dotenv()
app = Flask(__name__)
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
client = Groq(api_key=os.getenv("GROQ_API_KEY")) if os.getenv("GROQ_API_KEY") else None
RUNS = {}  # run_id -> shared context passed from step to step


def num(v):
    try:
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else round(f, 4)
    except (TypeError, ValueError):
        return None


def llm_json(system, user):
    if not client:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    r = client.chat.completions.create(
        model=MODEL, temperature=0.2, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return json.loads(r.choices[0].message.content)


# ---------- Step 1: gather ----------
def gather(ctx):
    t = yf.Ticker(ctx["ticker"])
    info = t.info or {}
    hist = t.history(period="1y")
    if hist.empty:
        raise ValueError(f"No price data found for '{ctx['ticker']}'. Use Yahoo symbols, e.g. AAPL or RELIANCE.NS")
    news = []
    for n in (t.news or [])[:10]:
        c = n.get("content", n)
        if c.get("title"):
            news.append({"title": c["title"], "publisher": (c.get("provider") or {}).get("displayName", c.get("publisher", ""))})
    try:
        q = t.quarterly_income_stmt
        margins = []
        for col in list(q.columns)[:6][::-1]:
            rev, gp, oi = q.at["Total Revenue", col], q.at.get("Gross Profit", col) if "Gross Profit" in q.index else None, q.at["Operating Income", col] if "Operating Income" in q.index else None
            margins.append({"q": str(col)[:10], "gross": num(gp / rev * 100) if gp is not None else None, "operating": num(oi / rev * 100) if oi is not None else None})
    except Exception:
        margins = []
    ctx.update(info=info, hist=hist, news=news, margins=margins)
    return {"name": info.get("longName", ctx["ticker"]), "sector": info.get("sector", "n/a"), "industry": info.get("industry", "n/a"),
            "price": num(hist["Close"].iloc[-1]), "currency": info.get("currency", ""),
            "sources": ["Yahoo Finance: prices", "Yahoo Finance: company financials", f"Yahoo Finance: {len(news)} news headlines"]}


# ---------- Step 2: validate ----------
def validate(ctx):
    info, hist = ctx["info"], ctx["hist"]
    fields = ["marketCap", "trailingPE", "profitMargins", "returnOnEquity", "debtToEquity", "revenueGrowth"]
    checks = [{"check": f"{f} available", "ok": info.get(f) is not None} for f in fields]
    checks += [{"check": "At least 200 trading days of prices", "ok": len(hist) >= 200},
               {"check": "No missing closing prices", "ok": not hist["Close"].isna().any()},
               {"check": "News headlines available", "ok": len(ctx["news"]) > 0},
               {"check": "Quarterly margin history available", "ok": len(ctx["margins"]) >= 4}]
    return {"checks": checks, "quality": round(100 * sum(c["ok"] for c in checks) / len(checks))}


# ---------- Step 3: KPIs ----------
def kpis(ctx):
    i = ctx["info"]
    pct = lambda k: num(i[k] * 100) if i.get(k) is not None else None
    k = {"Market cap": num(i.get("marketCap")), "P/E (TTM)": num(i.get("trailingPE")), "Forward P/E": num(i.get("forwardPE")),
         "P/B": num(i.get("priceToBook")), "Gross margin %": pct("grossMargins"), "Operating margin %": pct("operatingMargins"),
         "Net margin %": pct("profitMargins"), "ROE %": pct("returnOnEquity"), "Debt/Equity": num(i.get("debtToEquity")),
         "Current ratio": num(i.get("currentRatio")), "Revenue growth %": pct("revenueGrowth"),
         "Earnings growth %": pct("earningsGrowth"), "Dividend yield %": num(i.get("dividendYield")), "Beta": num(i.get("beta"))}
    m = [x["operating"] for x in ctx["margins"] if x["operating"] is not None]
    trend = "unknown"
    if len(m) >= 3:
        trend = "declining" if m[-1] < m[0] - 1 else "expanding" if m[-1] > m[0] + 1 else "stable"
    ctx["kpis"], ctx["margin_trend"] = k, trend
    return {"kpis": k, "margins": ctx["margins"], "margin_trend": trend}


# ---------- Step 4: benchmark ----------
def benchmark(ctx):
    peers = ctx.get("peers") or []
    if not peers:
        i = ctx["info"]
        peers = llm_json("Reply as JSON {\"peers\": [..]} with exactly 3 Yahoo Finance ticker symbols of close competitors. Keep the same exchange suffix (e.g. .NS) as the input ticker.",
                         f"Ticker {ctx['ticker']}, {i.get('longName')}, industry {i.get('industry')}").get("peers", [])[:3]
    rows = []
    for sym in [ctx["ticker"]] + peers:
        try:
            t = yf.Ticker(sym); inf = t.info or {}; h = t.history(period="1y")["Close"]
            g = lambda k: num(inf[k] * 100) if inf.get(k) is not None else None
            rows.append({"ticker": sym, "name": inf.get("shortName", sym), "pe": num(inf.get("trailingPE")), "op_margin": g("operatingMargins"),
                         "roe": g("returnOnEquity"), "rev_growth": g("revenueGrowth"), "ret_1y": num((h.iloc[-1] / h.iloc[0] - 1) * 100) if len(h) > 1 else None})
        except Exception:
            continue
    med = lambda key: num(np.nanmedian([r[key] for r in rows[1:] if r[key] is not None] or [np.nan]))
    summary = {k: med(k) for k in ["pe", "op_margin", "roe", "rev_growth", "ret_1y"]}
    ctx["bench"] = {"rows": rows, "peer_median": summary}
    return ctx["bench"]


# ---------- Step 5: sentiment ----------
def sentiment(ctx):
    if not ctx["news"]:
        ctx["sent"] = {"score": 0, "label": "Neutral", "items": [], "themes": []}
        return ctx["sent"]
    heads = "\n".join(f"{n}. {x['title']}" for n, x in enumerate(ctx["news"]))
    out = llm_json('Score each headline for the stock\'s outlook from -1 (very negative) to 1 (very positive). Return JSON {"scores":[numbers in order],"themes":["up to 3 short key themes"]}.', heads)
    sc = [max(-1, min(1, num(s) or 0)) for s in out.get("scores", [])]
    items = [{"title": x["title"], "publisher": x["publisher"], "score": sc[n] if n < len(sc) else 0} for n, x in enumerate(ctx["news"])]
    avg = round(float(np.mean([i["score"] for i in items])), 2)
    ctx["sent"] = {"score": avg, "label": "Positive" if avg > 0.15 else "Negative" if avg < -0.15 else "Neutral", "items": items, "themes": out.get("themes", [])}
    return ctx["sent"]


# ---------- Step 6: trend, forecast, risk ----------
def risk(ctx):
    c = ctx["hist"]["Close"]
    ret = c.pct_change().dropna()
    vol = float(ret.std() * math.sqrt(252) * 100)
    dd = float(((c / c.cummax()) - 1).min() * 100)
    d = c.diff(); gain = d.clip(lower=0).rolling(14).mean(); loss = (-d.clip(upper=0)).rolling(14).mean()
    rsi = float((100 - 100 / (1 + gain / loss)).iloc[-1])
    sma50, sma200 = float(c.rolling(50).mean().iloc[-1]), float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else None
    y = np.log(c.values[-90:]); x = np.arange(len(y)); slope, icpt = np.polyfit(x, y, 1)
    resid = float(np.std(y - (slope * x + icpt)))
    fx = np.arange(len(y), len(y) + 30)
    fc = np.exp(slope * fx + icpt)
    band = np.exp(1.5 * resid)
    k, de = ctx["kpis"], ctx["kpis"].get("Debt/Equity")
    flags = []
    if vol > 40: flags.append("High volatility")
    if dd < -25: flags.append("Deep drawdown in the past year")
    if de and de > 150: flags.append("High leverage (Debt/Equity)")
    if ctx["margin_trend"] == "declining": flags.append("Declining operating margins")
    if rsi > 70: flags.append("Overbought (RSI > 70)")
    if rsi < 30: flags.append("Oversold (RSI < 30)")
    if (k.get("Beta") or 0) > 1.3: flags.append("High market sensitivity (Beta)")
    if ctx["sent"]["score"] < -0.15: flags.append("Negative news sentiment")
    score = min(vol / 60, 1) * 30 + min(abs(dd) / 50, 1) * 25 + (15 if de and de > 150 else 7 if de and de > 80 else 0) \
        + (15 if ctx["margin_trend"] == "declining" else 0) + (10 if (k.get("Beta") or 0) > 1.3 else 0) + (5 if ctx["sent"]["score"] < -0.15 else 0)
    dates = [str(i.date()) for i in ctx["hist"].index]
    last = ctx["hist"].index[-1]
    fdates = [str(i.date()) for i in pd.bdate_range(last + pd.Timedelta(days=1), periods=30)]
    r = {"volatility": num(vol), "max_drawdown": num(dd), "rsi": num(rsi), "sma50": num(sma50), "sma200": num(sma200),
         "trend": "Uptrend" if slope > 0.0003 else "Downtrend" if slope < -0.0003 else "Sideways",
         "risk_score": round(min(score, 100)), "flags": flags,
         "dates": dates, "close": [num(v) for v in c], "sma50_series": [num(v) for v in c.rolling(50).mean()],
         "fdates": fdates, "forecast": [num(v) for v in fc], "f_low": [num(v / band) for v in fc], "f_high": [num(v * band) for v in fc],
         "forecast_30d_pct": num((fc[-1] / c.iloc[-1] - 1) * 100)}
    ctx["risk"] = r
    return r


# ---------- Step 7: report ----------
def report(ctx):
    brief = {"company": ctx["info"].get("longName"), "sector": ctx["info"].get("sector"), "kpis": ctx["kpis"], "margin_trend": ctx["margin_trend"],
             "peers": ctx["bench"], "sentiment": {k: ctx["sent"][k] for k in ("score", "label", "themes")},
             "risk": {k: ctx["risk"][k] for k in ("volatility", "max_drawdown", "rsi", "trend", "risk_score", "flags", "forecast_30d_pct")}}
    out = llm_json('You are a senior equity analyst. Using ONLY the data given, return JSON: {"recommendation":"Overweight|Hold|Underweight","confidence":0-100,'
                   '"headline":"one sentence","summary":"3-4 sentences","strengths":["..."],"risks":["..."],"actions":["2-4 concrete portfolio actions"],'
                   '"outlook":"forward-looking paragraph"}. Cite figures. Do not invent data.', json.dumps(brief, default=str))
    out["model"] = MODEL
    return out


STEPS = {"gather": gather, "validate": validate, "kpis": kpis, "benchmark": benchmark, "sentiment": sentiment, "risk": risk, "report": report}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/step/<name>", methods=["POST"])
def step(name):
    if name not in STEPS:
        return jsonify(error="Unknown step"), 404
    body = request.get_json(force=True)
    if name == "gather":
        ticker = (body.get("ticker") or "").strip().upper()
        if not ticker:
            return jsonify(error="Enter a ticker symbol."), 400
        rid = uuid.uuid4().hex
        RUNS[rid] = {"ticker": ticker, "peers": [p.strip().upper() for p in (body.get("peers") or "").split(",") if p.strip()]}
        if len(RUNS) > 50: RUNS.pop(next(iter(RUNS)))
    else:
        rid = body.get("run_id")
        if rid not in RUNS:
            return jsonify(error="Session expired. Start a new analysis."), 400
    try:
        data = STEPS[name](RUNS[rid])
    except Exception as e:
        return jsonify(error=str(e)), 500
    data["run_id"] = rid
    return jsonify(data)


if __name__ == "__main__":
    app.run(debug=True)
