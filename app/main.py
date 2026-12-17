"""FastAPI app: starts the desk (always in PAPER mode) and serves the dashboard.

Run: python -m app.main   then open http://localhost:8000
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.backtest import backtest_from_coinbase, result_to_json
from app.broker.paper import PaperBroker
from app.config import LIVE_CONFIRM_PHRASE, ROOT, load_config
from app.data import LiveFeed, MarketData
from app.db import Database
from app.desk import Desk
from app.notify import Notifier
from app.strategy import MIN_CANDLES

log = logging.getLogger("desk")
WEB = ROOT / "web"


class State:
    desk: Desk | None = None
    md: MarketData | None = None
    task: asyncio.Task | None = None
    backtest: dict | None = None
    backtest_running: bool = False
    backtest_error: str = ""
    startup_error: str = ""


S = State()


async def _boot() -> None:
    cfg = load_config()
    db = Database()
    S.md = MarketData(db=db)
    feed = LiveFeed(S.md, history_candles=(MIN_CANDLES + 100) * cfg.candle_factor)
    # Stage 3/4: the desk only has the PaperBroker. It always starts in paper mode.
    broker = PaperBroker(db, cfg.paper_starting_equity, cfg.fee_rate_taker, cfg.paper_slippage_pct)
    notifier = Notifier(cfg.secrets.get("TELEGRAM_BOT_TOKEN"), cfg.secrets.get("TELEGRAM_CHAT_ID"))
    desk = Desk(cfg, broker, feed, db, notifier)
    if not cfg.secrets.get("COINBASE_API_KEY"):
        desk.quote_note = (f"No Coinbase account connected. Paper trading with "
                           f"{cfg.paper_starting_equity:g} virtual {cfg.quote}.")
    S.desk = desk
    try:
        await desk.start()
        for a in desk.agents.values():
            await a.preview(int(time.time()))
    except Exception as e:  # noqa: BLE001
        S.startup_error = f"Startup problem: {type(e).__name__}: {e}"
        log.exception("startup failed")
    S.task = asyncio.create_task(desk.run_forever())


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    boot = asyncio.create_task(_boot())
    yield
    boot.cancel()
    if S.task:
        S.task.cancel()
    if S.md:
        await S.md.close()


app = FastAPI(title="Crypto Trading Desk", lifespan=lifespan)


def desk() -> Desk:
    if S.desk is None:
        raise HTTPException(503, "Desk is starting up")
    return S.desk


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/state")
async def state():
    if S.desk is None:
        return {"starting": True}
    snap = S.desk.snapshot()
    snap["startup_error"] = S.startup_error
    return snap


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    try:
        while True:
            await sock.send_json(await state())
            await asyncio.sleep(3)
    except (WebSocketDisconnect, RuntimeError):
        return


@app.get("/api/trades")
async def trades(fmt: str = "json"):
    rows = [dict(r) for r in desk().db.trades(1000)]
    if fmt != "csv":
        return rows
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["ts", "mode", "market", "side", "qty", "price", "fee", "pnl", "reason"],
                       extrasaction="ignore")
    w.writeheader()
    for r in rows:
        r["ts"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(r["ts"])) + " UTC"
        w.writerow(r)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=trades.csv"})


@app.get("/api/week")
async def week():
    """Last 7 UK days: best/worst 4h moves, what each agent did, honest notes."""
    return await asyncio.to_thread(desk().week)


@app.get("/api/candles/{base}")
async def candles(base: str):
    a = desk().agents.get(base.upper())
    if a is None:
        raise HTTPException(404, "unknown agent")
    return a.chart_candles()


@app.get("/api/quote/{base}")
async def quote(base: str):
    """Live best bid/ask from Coinbase (public data), for the live chart."""
    d = desk()
    a = d.agents.get(base.upper())
    if a is None or a.product is None:
        raise HTTPException(404, "unknown or unavailable market")
    q = await d.feed.quote(a.product_id) if hasattr(d.feed, "quote") else None
    if q is None:
        return {"price": a.last_price, "ts": int(time.time()), "live": False}
    return {"price": (q.bid + q.ask) / 2, "bid": q.bid, "ask": q.ask, "ts": int(time.time()), "live": True}


@app.get("/api/chat")
async def chat(days: int = 7):
    return desk().db.chat(since=int(time.time()) - min(days, 31) * 86400)


@app.get("/api/decisions")
async def decisions(agent: str | None = None, limit: int = 200):
    return [dict(r) for r in desk().db.decisions(agent, min(limit, 1000))]


@app.post("/api/agents/{base}/{action}")
async def agent_action(base: str, action: str):
    d = desk()
    if base not in d.agents or action not in ("pause", "resume"):
        raise HTTPException(404)
    d.set_agent_paused(base, action == "pause")
    return {"ok": True}


@app.post("/api/kill")
async def kill():
    return {"message": await desk().kill_switch()}


@app.post("/api/resume")
async def resume():
    desk().resume()
    return {"message": "Desk resumed. Note: stops cancelled by the kill switch are re-placed on restart."}


@app.post("/api/close_all")
async def close_all():
    return {"message": await desk().close_all()}


class LiveConfirm(BaseModel):
    phrase: str


@app.post("/api/live/confirm")
async def live_confirm(body: LiveConfirm):
    d = desk()
    if not d.cfg.live_allowed_by_env:
        return JSONResponse({"message": "Live mode is off: .env does not have MODE=live."}, 400)
    if body.phrase.strip() != LIVE_CONFIRM_PHRASE:
        return JSONResponse({"message": "Phrase does not match. Still in PAPER mode."}, 400)
    # The live Coinbase broker is built in stages 5-6. Until then this never switches.
    return JSONResponse({"message": "The live Coinbase broker is not built yet. Still in PAPER mode."}, 400)


class BacktestReq(BaseModel):
    days: int = 90
    equity: float | None = None


@app.post("/api/backtest")
async def run_backtest(req: BacktestReq):
    d = desk()
    if S.backtest_running:
        return {"message": "A backtest is already running"}
    S.backtest_running, S.backtest_error = True, ""

    async def go():
        try:
            r = await backtest_from_coinbase(d.cfg, max(7, min(req.days, 730)),
                                             req.equity or d.cfg.paper_starting_equity,
                                             d.cfg.fee_rate_taker, db=d.db, candle_factor=d.cfg.candle_factor)
            j = result_to_json(r)
            step = max(1, len(j["equity_curve"]) // 600)
            j["equity_curve"] = j["equity_curve"][::step]
            S.backtest = j
        except Exception as e:  # noqa: BLE001
            S.backtest_error = f"{type(e).__name__}: {e}"
            log.exception("backtest failed")
        finally:
            S.backtest_running = False

    asyncio.create_task(go())
    return {"message": "Backtest started"}


@app.get("/api/backtest")
async def get_backtest():
    return {"running": S.backtest_running, "error": S.backtest_error, "result": S.backtest}


def main() -> None:
    import uvicorn

    cfg = load_config()
    print("\n  Trading desk starting in PAPER mode" + (" (MODE=live is set in .env, but live needs the "
          "dashboard confirmation and the live broker)" if cfg.live_allowed_by_env else "") + ".")
    print("  Open http://localhost:8000\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
