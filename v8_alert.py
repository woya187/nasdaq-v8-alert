#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
纳指 V8.0「快趋势 + 分级超跌 + 半仓突破 + 分级杠杆」每日信号 → PushPlus 微信推送

用法:
    python v8_alert.py                     # 正常运行(每日信号, 推送到 PushPlus)
    python v8_alert.py --dry-run           # 只打印, 不推送、不写 state.json
    python v8_alert.py --mode test         # 发一条链路测试推送
    python v8_alert.py --csv path/to.csv   # 离线回放本地 CSV(列: date, close)
    python v8_alert.py --tier conservative # 换档位: conservative/standard/plus/aggressive/max

环境变量:
    PUSHPLUS_TOKEN   PushPlus token(必填, 在 GitHub 仓库 Settings → Secrets → Actions 里配置)
    PUSHPLUS_TOPIC   可选: PushPlus 群组编码(不填=推给自己)

策略: 信号在 纳斯达克综合指数(^IXIC) 日线上计算, 一字不改沿用 V6 规则;
      按「今天站场的是哪条腿」分配杠杆与资产(V8.0 标准版):
        趋势腿 T          → QQQ 75% + QLD 25%          (敞口 1.25x)
        超跌腿 D·牛市     → QLD 100%                   (敞口 2.00x)
        超跌腿 D·熊市     → QQQ 70% + IEF 27% + GLD 3% (仓位 0.7, 不加杠杆)
        突破腿 B          → QQQ 50% + IEF 45% + GLD 5%
        空仓 0            → IEF 90% + GLD 10%
      口径: T 日收盘定信号 → 收盘成交(回测口径) → 持有 T+1 日。推送在收盘后送达,
      你在「下一个交易日开盘」用 MOO 单执行(等效回测: 标准版 22.6%/年, 回撤 -23.0%; 见 README)。
"""
import argparse
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_PATH = os.path.join(HERE, "state.json")
CONFIG_PATH = os.path.join(HERE, "config.json")
WARMUP = 25

# ----------------------------------------------------------------------------
# 档位配置(与说明书 V8.0 一致)
# ----------------------------------------------------------------------------
TIERS = {
    "conservative": {"label": "稳健档", "lev_T": 1.10, "lev_D_bull": 1.25},
    "standard":     {"label": "标准版", "lev_T": 1.25, "lev_D_bull": 2.00},
    "plus":         {"label": "进取档", "lev_T": 1.50, "lev_D_bull": 2.00},
    "aggressive":   {"label": "激进档", "lev_T": 1.75, "lev_D_bull": 2.00},
    "max":          {"label": "极限档", "lev_T": 2.00, "lev_D_bull": 2.50},
}
LEV_D_BEAR = 1.00
LEV_B = 1.00
GLD_SHARE = 0.10          # 现金桶里 GLD 占比(其余 IEF)
TREND_VOL_MAX = 0.30
TREND_BUF = 0.02
BRAKE_WIN, BRAKE_DROP = 30, 0.06
DIP_VOL_MAX, RSI_MAX = 0.40, 40.0
STOP_BULL, STOP_BEAR, MAX_HOLD = 0.08, 0.05, 15
BEAR_SCALE = 0.70
BRK_N, BRK_EXIT, BRK_W = 50, 50, 0.5
CONFIRM1_VOL = 0.20
REENTRY_DAYS = 20

# ----------------------------------------------------------------------------
# 数据源
# ----------------------------------------------------------------------------
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def _http(url, timeout=30, retries=3):
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:  # noqa
            last = e
            time.sleep(2 + 2 * k)
    raise RuntimeError(f"HTTP 失败 {url}: {last}")


def fetch_yahoo(symbol="^IXIC", rng="5y", host="query1.finance.yahoo.com"):
    url = (f"https://{host}/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?range={rng}&interval=1d&includePrePost=false")
    js = json.loads(_http(url))
    res = js["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    close = q["close"]
    tz = res["meta"].get("exchangeTimezoneName", "America/New_York")
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(tz).normalize().tz_localize(None)
    s = pd.Series(close, index=idx, dtype="float64").dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def fetch_stooq(symbol="^ndq"):
    url = f"https://stooq.com/q/d/l/?s={urllib.parse.quote(symbol)}&i=d"
    txt = _http(url)
    if "<html" in txt.lower()[:200]:
        raise RuntimeError("stooq 返回了验证页(需 JS)")
    df = pd.read_csv(io.StringIO(txt))
    if "Close" not in df.columns or len(df) < 300:
        raise RuntimeError("stooq 数据异常")
    df["Date"] = pd.to_datetime(df["Date"])
    s = df.set_index("Date")["Close"].astype(float).sort_index()
    return s.dropna()


def fetch_ixic_history():
    """依次尝试多个数据源; 返回 (Series[name=close], 来源名)"""
    errs = []
    for name, fn in [
        ("yahoo-query1", lambda: fetch_yahoo("^IXIC", "5y", "query1.finance.yahoo.com")),
        ("yahoo-query2", lambda: fetch_yahoo("^IXIC", "5y", "query2.finance.yahoo.com")),
        ("stooq", lambda: fetch_stooq("^ndq")),
    ]:
        try:
            s = fn()
            if len(s) > 300:
                return s, name
            errs.append(f"{name}: 只有 {len(s)} 条")
        except Exception as e:  # noqa
            errs.append(f"{name}: {e}")
    raise RuntimeError("所有数据源均失败 → " + " | ".join(errs))


def load_csv_history(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    cols = {c.strip().lower(): c for c in df.columns}
    dcol = cols.get("date") or cols.get("time") or df.columns[0]
    ccol = cols.get("close") or cols.get("收盘") or cols.get("收盘价") or df.columns[-1]
    raw = df[dcol].astype(str).str.strip()
    if raw.str.fullmatch(r"\d{8}").all():
        dt = pd.to_datetime(raw, format="%Y%m%d")
    else:
        dt = pd.to_datetime(df[dcol])
    s = pd.Series(df[ccol].astype(float).values, index=pd.DatetimeIndex(dt)).sort_index()
    return s[~s.index.duplicated(keep="last")]


# ----------------------------------------------------------------------------
# 信号引擎 —— 与回测库 v6_lib.signals_v6 完全一致
# ----------------------------------------------------------------------------
def indicators(close: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(index=close.index)
    c = close.astype(float)
    df["close"] = c
    df["ret"] = c.pct_change()
    df["vol20"] = df["ret"].rolling(20).std() * np.sqrt(252)
    d = c.diff()
    up = d.clip(lower=0); dn = -d.clip(upper=0)
    ru = up.ewm(alpha=1 / 14, adjust=False).mean()
    rd = dn.ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi14"] = 100 - 100 / (1 + ru / rd)
    df["ma5"] = c.rolling(5).mean()
    df["ma20"] = c.rolling(20).mean()
    df["ma50"] = c.rolling(50).mean()
    df["ma200"] = c.rolling(200).mean()
    mid = c.rolling(20).mean()
    df["lower"] = (mid - 2.0 * c.rolling(20).std()).values
    df["hi_b"] = c.rolling(BRAKE_WIN).max().values
    df["hh50"] = c.rolling(BRK_N).max().shift(1).values
    return df


def signals_v6(df: pd.DataFrame) -> pd.DataFrame:
    """输入含 close/vol20/rsi14/ma5/ma20/ma50/ma200/lower/hi_b/hh50 的 DataFrame.
    返回附加 trend_pos / dip_pos / brk_pos / pos / state / sub 的副本."""
    c = df["close"].values; v = df["vol20"].values; r14 = df["rsi14"].values
    m20 = df["ma20"].values; m5 = df["ma5"].values; m200 = df["ma200"].values
    lower = df["lower"].values; hi_b = df["hi_b"].values
    hh = df["hh50"].values; m_brk = df["ma50"].values
    n = len(c); W = WARMUP

    trend = np.zeros(n); st = 0; cnt = 0; last_exit = -10 ** 6
    for i in range(n):
        if i < W or np.isnan(m20[i]) or np.isnan(v[i]) or np.isnan(hi_b[i]):
            continue
        if st == 0:
            cond = (c[i] > m20[i]) and (v[i] < TREND_VOL_MAX)
            cnt = cnt + 1 if cond else 0
            need = 1 if v[i] < CONFIRM1_VOL else 2
            ent = cond and cnt >= need
            if (not ent) and (i - last_exit) <= REENTRY_DAYS and cond:
                ent = True
            if ent:
                st = 1; cnt = 0
        else:
            out = (c[i] < m20[i] * (1 - TREND_BUF)) or (v[i] >= TREND_VOL_MAX) or (c[i] < hi_b[i] * (1 - BRAKE_DROP))
            if out:
                st = 0; cnt = 0; last_exit = i
        trend[i] = 1.0 if st == 1 else 0.0

    dip = np.zeros(n); st = 0; e = 0
    for i in range(n):
        if i < W or np.isnan(lower[i]) or np.isnan(m200[i]):
            continue
        if st == 0:
            if (c[i] < lower[i]) and (v[i] < DIP_VOL_MAX) and (r14[i] < RSI_MAX):
                st = 1; e = i
        else:
            stop = STOP_BULL if c[i] > m200[i] else STOP_BEAR
            if (c[i] > m5[i]) or (c[i] / c[e] - 1 < -stop) or (i - e >= MAX_HOLD):
                st = 0
        if st == 1:
            dip[i] = 1.0 if c[i] > m200[i] else BEAR_SCALE

    brk = np.zeros(n); st = 0
    for i in range(n):
        if i < max(W, BRK_N) or np.isnan(hh[i]) or np.isnan(v[i]) or np.isnan(m_brk[i]):
            continue
        if st == 0:
            if (c[i] > hh[i]) and (v[i] < TREND_VOL_MAX):
                st = 1
        else:
            if c[i] < m_brk[i]:
                st = 0
        brk[i] = 1.0 if st == 1 else 0.0

    pos = np.maximum(np.maximum(trend, dip), brk * BRK_W)
    out = df.copy()
    out["trend_pos"] = trend
    out["dip_pos"] = dip
    out["brk_pos"] = brk
    out["pos"] = pos
    st_arr = np.where(pos == 0, "0", np.where(trend >= 1.0, "T", np.where(dip > 0, "D", "B")))
    out["state"] = st_arr
    out["sub"] = np.where((out["state"] == "D") & (c > m200), "bull",
                          np.where(out["state"] == "D", "bear", ""))
    return out


# ----------------------------------------------------------------------------
# V8.0 资产映射
# ----------------------------------------------------------------------------
def split_equity(e: float) -> dict:
    """把权益敞口 e (0~3x) 拆成 QQQ/QLD/TQQQ 权重(权重和<=1, 余额给现金桶)"""
    w = {"QQQ": 0.0, "QLD": 0.0, "TQQQ": 0.0}
    if e <= 1.0:
        w["QQQ"] = e
    elif e <= 2.0:
        w["QQQ"] = 2.0 - e; w["QLD"] = e - 1.0
    elif e <= 3.0:
        w["QLD"] = 3.0 - e; w["TQQQ"] = e - 2.0
    else:
        w["TQQQ"] = 1.0 + (e - 3.0) / 3.0
    return w


def target_weights(state: str, sub: str, tier: str) -> tuple:
    """返回 (pos, expo, weights dict)"""
    cfg = TIERS[tier]
    cash_part = 0.0
    if state == "T":
        pos, expo = 1.0, cfg["lev_T"]
    elif state == "D" and sub == "bull":
        pos, expo = 1.0, cfg["lev_D_bull"]
    elif state == "D":
        pos, expo = BEAR_SCALE, BEAR_SCALE * LEV_D_BEAR
    elif state == "B":
        pos, expo = BRK_W, BRK_W * LEV_B
    else:
        pos, expo = 0.0, 0.0
    w = split_equity(expo)
    cash_part = max(0.0, 1.0 - sum(w.values()))
    w["IEF"] = cash_part * (1 - GLD_SHARE)
    w["GLD"] = cash_part * GLD_SHARE
    return pos, expo, w


def state_label(state: str, sub: str) -> str:
    if state == "T":
        return "趋势腿 T"
    if state == "D":
        return "超跌腿 D·牛市" if sub == "bull" else "超跌腿 D·熊市"
    if state == "B":
        return "突破腿 B"
    return "空仓 0"


# ----------------------------------------------------------------------------
# 文案
# ----------------------------------------------------------------------------
def pct(x):
    return f"{x * 100:.1f}%"


def weights_str(w: dict) -> str:
    names = [("QQQ", "QQQ"), ("QLD", "QLD"), ("TQQQ", "TQQQ"), ("IEF", "IEF"), ("GLD", "GLD")]
    parts = [f"{lab} {w[k] * 100:.0f}%" for k, lab in names if w.get(k, 0) > 1e-9]
    return " + ".join(parts) if parts else "全现金"


def diff_weights(prev: dict, cur: dict) -> list:
    """返回需要做的交易: [(资产, 从% → 到%, 动作)]"""
    rows = []
    for k in ["QQQ", "QLD", "TQQQ", "IEF", "GLD"]:
        a, b = prev.get(k, 0.0), cur.get(k, 0.0)
        if abs(b - a) > 1e-6:
            act = "买入" if b > a else "卖出"
            rows.append((k, a, b, act, abs(b - a)))
    return rows


def dip_entry_info(df):
    """若最后一根处于超跌腿, 返回 (入场日收盘, 已持有交易日数); 否则 (None, 0)"""
    dip = df["dip_pos"].values
    n = len(dip)
    if n == 0 or dip[-1] <= 0:
        return None, 0
    e = n - 1
    while e > 0 and dip[e - 1] > 0:
        e -= 1
    return float(df["close"].values[e]), int(n - 1 - e + 1)


def trade_plan(row, state, sub, tier, df):
    """买入信号/持仓期间最关键的三件事: 买多少仓位、止损在哪、止盈在哪。
    返回 dict(buy, stop, take, short); 空仓返回 None"""
    if state == "0":
        return None
    c = float(row["close"])
    ma20 = float(row["ma20"]); ma5 = float(row["ma5"]); ma50 = float(row["ma50"])
    hb = float(row["hi_b"])
    pos, expo, w = target_weights(state, sub, tier)
    ws = weights_str(w)
    if state == "T":
        lev = (expo - 1) * 100
        buy = (f"用总资金 <b>{expo * 100:.0f}%</b> 买权益（{pos * 100:.0f}% 自有资金 + 融资 {lev:.0f}% 杠杆）：<b>{ws}</b>")
        s1 = ma20 * 0.98
        s2 = hb * 0.94
        stop = (f"收盘 &lt; MA20×0.98 = <b>{s1:.0f}</b>（较今收 {c:.0f} 为 {s1 / c - 1:+.1%}）；"
                f"或收盘 &lt; 30日高×0.94 = <b>{s2:.0f}</b>（{s2 / c - 1:+.1%}）；"
                f"或 vol20 ≥ 30%（今天 {row['vol20'] * 100:.1f}%）→ 次日开盘全部卖出")
        take = (f"无固定目标价，<b>移动止盈</b>：从最高收盘回撤约 6% 就走 —— 收盘 &lt; 30日高×0.94 = "
                f"<b>{s2:.0f}</b>（这条线随新高每天上移，不设上限）")
        short = f"买{expo * 100:.0f}%仓·止损{s1:.0f}·移动止盈{s2:.0f}"
    elif state == "D":
        bull = (sub == "bull")
        stop_pct = STOP_BULL if bull else STOP_BEAR
        ec, held = dip_entry_info(df)
        e = ec if ec is not None else c
        if bull:
            buy = f"用总资金 <b>{expo * 100:.0f}%</b> 买权益（2 倍杠杆，满仓）：<b>{ws}</b>"
        else:
            buy = f"用总资金 <b>{expo * 100:.0f}%</b> 买权益（0.7 仓，不加杠杆）：<b>{ws}</b>"
        stop = (f"收盘较入场价 {e:.0f} 跌超 {stop_pct * 100:.0f}% = <b>{e * (1 - stop_pct):.0f}</b>"
                f"（较今收 {e * (1 - stop_pct) / c - 1:+.1%}）→ 次日开盘全部卖出")
        take = (f"收盘 &gt; MA5 = <b>{ma5:.0f}</b>（较今收 {ma5 / c - 1:+.1%}）即止盈离场；"
                f"或持有满 15 个交易日（已持有 {held} 天）也走")
        short = f"买{expo * 100:.0f}%仓·止损{e * (1 - stop_pct):.0f}·止盈MA5 {ma5:.0f}"
    elif state == "B":
        buy = f"用总资金 <b>{expo * 100:.0f}%</b> 买权益（半仓，不加杠杆）：<b>{ws}</b>"
        stop = f"收盘 &lt; MA50 = <b>{ma50:.0f}</b>（较今收 {ma50 / c - 1:+.1%}）→ 次日开盘卖出这半仓"
        take = f"无固定目标价：收盘跌破 MA50（<b>{ma50:.0f}</b>）才走，让利润奔跑（MA50 每天更新）"
        short = f"买{expo * 100:.0f}%仓·止损MA50 {ma50:.0f}"
    else:
        return None
    return {"buy": buy, "stop": stop, "take": take, "short": short}


def next_day_levels(row, state, sub, df):
    """给出「下一个交易日盯什么价位」（止损 / 止盈 / 触发条件）"""
    c = float(row["close"])
    ma20 = float(row["ma20"]); ma5 = float(row["ma5"]); ma50 = float(row["ma50"])
    hh50 = float(row["hh50"]); lower = float(row["lower"]); hb = float(row["hi_b"]); m200 = float(row["ma200"])
    out = []
    if state == "T":
        out.append(f"🛑 止损：收盘 &lt; MA20×0.98 = <b>{ma20 * 0.98:.0f}</b>（较今收 {ma20 * 0.98 / c - 1:+.1%}，−2% 缓冲）")
        out.append(f"🎯 移动止盈：收盘 &lt; 30日高×0.94 = <b>{hb * 0.94:.0f}</b>（较今收 {hb * 0.94 / c - 1:+.1%}，崩盘刹车）")
        out.append(f"⚡ 熔断：vol20 ≥ 30%（今天 {row['vol20'] * 100:.1f}%）")
    elif state == "0":
        out.append(f"买入①趋势腿：收盘 &gt; MA20 = <b>{ma20:.0f}</b> 且 vol20&lt;30%（vol20&lt;20% 只需 1 日，否则连 2 日）")
        out.append(f"买入②超跌腿：收盘 &lt; 布林下轨 = <b>{lower:.0f}</b> 且 vol20&lt;40% 且 RSI14&lt;40")
        out.append(f"买入③突破腿：收盘 &gt; 50日高 = <b>{hh50:.0f}</b> 且 vol20&lt;30%（买半仓）")
    elif state == "D":
        stop = STOP_BULL if sub == "bull" else STOP_BEAR
        ec, held = dip_entry_info(df)
        out.append(f"🎯 止盈：收盘 &gt; MA5 = <b>{ma5:.0f}</b>（较今收 {ma5 / c - 1:+.1%}，反弹到 5 日线就走）")
        if ec is not None:
            out.append(f"🛑 止损：较入场价 {ec:.0f} 跌超 {stop * 100:.0f}% = <b>{ec * (1 - stop):.0f}</b>（较今收 {ec * (1 - stop) / c - 1:+.1%}）")
            out.append(f"⏳ 时间止盈：持有满 15 个交易日（已持有 {held} 天）")
        out.append(f"（牛/熊按 信号日收盘 vs MA200={m200:.0f} 划分；熊市只 0.7 仓不加杠杆）")
    elif state == "B":
        out.append(f"🛑 止损：收盘 &lt; MA50 = <b>{ma50:.0f}</b>（较今收 {ma50 / c - 1:+.1%}，平掉这半仓）")
        out.append(f"🎯 止盈：无固定目标价，跌破 MA50 才走")
    return out


def build_message(last, prev, tier, df, hist_ret=None):
    cfg = TIERS[tier]
    st, sub = last["state"], last["sub"]
    pst, psub = prev["state"], prev["sub"]
    changed = (st != pst) or (sub != psub)
    d = last.name.strftime("%Y-%m-%d")
    pos, expo, w = target_weights(st, sub, tier)
    _, _, pw = target_weights(pst, psub, tier)

    if changed:
        if st == "0":
            icon, head = "🔴", "卖出信号 → 空仓"
        elif pst == "0":
            icon, head = "🟢", f"买入信号 → {state_label(st, sub)}"
        else:
            icon, head = "🔁", f"换腿 → {state_label(st, sub)}"
    else:
        icon, head = "⚪", f"持仓不变：{state_label(st, sub)}"

    plan = trade_plan(last, st, sub, tier, df)
    title = f"{icon} 纳指V8[{cfg['label']}] {head}｜{d}"
    if changed and plan is not None:
        t2 = f"{icon} 纳指V8[{cfg['label']}] {head}｜{d}｜{plan['short']}"
        if len(t2) <= 95:
            title = t2
    if len(title) > 95:
        title = title[:92] + "..."

    # 正文(HTML)
    rows = []
    rows.append(f"<p style='font-size:16px'><b>{head}</b><br>信号日：<b>{d}</b>（美东收盘）｜纳指综指收盘 <b>{last['close']:.2f}</b></p>")
    if changed:
        rows.append(f"<p>昨日状态：{state_label(pst, psub)} → 今日：<b>{state_label(st, sub)}</b></p>")

    # 核心结论块：买多少 / 止损 / 止盈
    if plan is not None:
        box_title = "📌 本次操作（下一个交易日美股开盘 MOO 执行）" if changed else "📌 当前持仓纪律（每天更新）"
        rows.append(
            "<div style='background:#fff8e1;border-left:4px solid #ff9800;padding:8px 10px;margin:8px 0;font-size:15px'>"
            f"<div style='font-weight:700;margin-bottom:4px'>{box_title}</div>"
            f"<div><b>💰 买入多少：</b>{plan['buy']}</div>"
            f"<div><b>🛑 止损：</b>{plan['stop']}</div>"
            f"<div><b>🎯 止盈：</b>{plan['take']}</div>"
            "</div>")
        if st == "D":
            rows.append("<p style='font-size:12px;color:#888'>注：止损价按信号日收盘价计算；若次日开盘成交价不同，按「成交价 ×（1 − 止损%）」同比例折算。</p>")
    elif changed and st == "0":
        rows.append("<div style='background:#ffebee;border-left:4px solid #f44336;padding:8px 10px;margin:8px 0;font-size:15px'>"
                    "<b>🔴 全部卖出：</b>清掉 QQQ / QLD / TQQQ，换成 IEF 90% + GLD 10%（下一个交易日开盘 MOO 执行）</div>")

    # 仓位表
    rows.append("<table border='1' cellspacing='0' cellpadding='6' style='border-collapse:collapse;font-size:14px'>")
    rows.append("<tr style='background:#f2f2f2'><th>资产</th><th>目标权重</th><th>操作</th></tr>")
    names = [("QQQ", "QQQ 纳指100"), ("QLD", "QLD 2x纳指"), ("TQQQ", "TQQQ 3x纳指"), ("IEF", "IEF 7-10年美债"), ("GLD", "GLD 黄金")]
    diffs = {r[0]: r for r in diff_weights(pw, w)}
    for k, lab in names:
        v = w.get(k, 0.0)
        if k in diffs:
            _, a, b, act, amt = diffs[k]
            op = f"<b>{act} {amt * 100:.0f}%（{a * 100:.0f}% → {b * 100:.0f}%）</b>"
        else:
            op = "不动" if v > 1e-9 or pw.get(k, 0) < 1e-9 else f"清仓（原 {pw.get(k, 0) * 100:.0f}%）"
        rows.append(f"<tr><td>{lab}</td><td>{v * 100:.0f}%</td><td>{op}</td></tr>")
    rows.append("</table>")
    rows.append(f"<p style='font-size:13px;color:#666'>仓位 {pos * 100:.0f}%｜权益敞口 {expo:.2f}x｜{state_label(st, sub)}</p>")

    # 关键指标
    rows.append("<p style='font-size:13px'>"
                f"收盘 {last['close']:.0f}｜MA20 {last['ma20']:.0f}｜MA50 {last['ma50']:.0f}｜MA200 {last['ma200']:.0f}｜"
                f"vol20 {last['vol20'] * 100:.1f}%｜RSI14 {last['rsi14']:.1f}｜布林下轨 {last['lower']:.0f}</p>")

    # 明日触发价位
    rows.append("<p style='font-size:13px'><b>下一个交易日盯这些价位：</b><br>" +
                "<br>".join(next_day_levels(last, st, sub, df)) + "</p>")

    rows.append("<p style='font-size:12px;color:#888'>执行：收到本条后，<b>下一个交易日美股开盘（美东 9:30 ＝ 北京 21:30 冬令 / 22:30 夏令）</b>用 MOO 开盘市价单按上表把组合调平"
                "（等效回测：标准版 22.6%/年、回撤 −23.0%；若拖到次日收盘才成交只有 18.5%/年、−30.7%）。</p>"
                "<p style='font-size:12px;color:#aaa'>本推送为量化模型信号，不构成投资建议。</p>")
    content = "<div style='font-family:-apple-system,Segoe UI,Microsoft YaHei,sans-serif;line-height:1.6'>" + "\n".join(rows) + "</div>"
    return title, content, changed


# ----------------------------------------------------------------------------
# PushPlus
# ----------------------------------------------------------------------------
def pushplus_send(token, title, content, topic=None, template="html", timeout=30):
    body = {"token": token, "title": title, "content": content, "template": template}
    if topic:
        body["topic"] = topic
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request("https://www.pushplus.plus/send", data=data,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        js = json.loads(r.read().decode("utf-8"))
    if js.get("code") != 200:
        raise RuntimeError(f"PushPlus 返回错误: {js}")
    return js


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def load_config():
    cfg = {}
    if os.path.exists(CONFIG_PATH):
        try:
            cfg = json.load(open(CONFIG_PATH, encoding="utf-8"))
        except Exception:
            cfg = {}
    return cfg


def _drop_incomplete_today(df):
    """如果最后一根 K 线是今天(美东)且美东还没到 16:00 收盘, 丢掉它(盘中手动触发时防止用到半截K线)"""
    try:
        from zoneinfo import ZoneInfo
        now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        now_et = datetime.now(timezone.utc) - timedelta(hours=5)
    last_dt = df.index[-1]
    if last_dt.date() == now_et.date() and (now_et.hour < 16 or (now_et.hour == 16 and now_et.minute < 5)):
        print(f"[warn] {last_dt.date()} 美股尚未收盘(美东 {now_et:%H:%M}), 丢弃当日未完成K线, 改用上一交易日")
        return df.iloc[:-1]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="daily", choices=["daily", "test"])
    ap.add_argument("--tier", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--csv", default=None, help="离线回放本地 CSV")
    ap.add_argument("--force", action="store_true", help="忽略 state 去重, 强制推送")
    args = ap.parse_args()

    cfg_file = load_config()
    tier = args.tier or os.environ.get("TIER") or cfg_file.get("tier") or "standard"
    if tier not in TIERS:
        raise SystemExit(f"未知档位 {tier}; 可选 {list(TIERS)}")
    token = os.environ.get("PUSHPLUS_TOKEN") or cfg_file.get("pushplus_token") or ""
    topic = os.environ.get("PUSHPLUS_TOPIC") or cfg_file.get("pushplus_topic") or None

    if args.mode == "test":
        title = "✅ 纳指V8 推送链路测试"
        content = ("<p>PushPlus 链路 OK。你将在每个美股交易日收盘后收到「纳指V8」策略的买卖信号推送。</p>"
                   f"<p style='color:#666;font-size:12px'>档位：{TIERS[tier]['label']}｜测试时间：{datetime.now():%Y-%m-%d %H:%M}</p>")
        if args.dry_run or not token:
            print("[dry-run/无 token] 测试推送内容：", title); return 0
        print("PushPlus 返回:", pushplus_send(token, title, content, topic))
        return 0

    # 1) 数据
    if args.csv:
        s = load_csv_history(args.csv); src = f"csv:{os.path.basename(args.csv)}"
    else:
        s, src = fetch_ixic_history()
    df = indicators(s)
    df = signals_v6(df)
    # 只保留已收盘的完整交易日; 若最后一根是当天美东日期且现在还没收盘, 丢弃(用倒数第二根)
    if not args.csv:
        df = _drop_incomplete_today(df)
    last = df.iloc[-1]; prev = df.iloc[-2]
    print(f"[data] 来源 {src}, {len(df)} 根, 最新 {df.index[-1].date()} close={last['close']:.2f}")

    # 2) 去重: 同一信号日不重复推送
    prev_state = {}
    if os.path.exists(STATE_PATH):
        try:
            prev_state = json.load(open(STATE_PATH, encoding="utf-8"))
        except Exception:
            prev_state = {}
    last_date = str(df.index[-1].date())
    if (not args.force) and prev_state.get("last_date") == last_date and args.mode == "daily":
        print(f"[skip] {last_date} 已推送过({prev_state.get('title')!r}), 无新交易日数据, 退出")
        return 0

    # 3) 文案
    title, content, changed = build_message(last, prev, tier, df)
    pos, expo, w = target_weights(last["state"], last["sub"], tier)
    print("=" * 70)
    print("TITLE:", title)
    print("STATE:", state_label(last["state"], last["sub"]), "changed=", changed,
          "| pos", pos, "expo", expo, "| weights", {k: round(v, 3) for k, v in w.items() if v > 0})
    print("-" * 70)
    print(content[:1500].replace("<br>", "\n"))
    print("=" * 70)

    # 4) 推送
    ok = False
    if args.dry_run:
        print("[dry-run] 不推送")
    else:
        if not token:
            raise SystemExit("缺少 PUSHPLUS_TOKEN（环境变量或 config.json）")
        js = pushplus_send(token, title, content, topic)
        ok = True
        print("PushPlus 返回:", js)

    # 5) 写回 state(供 GitHub Actions 提交回仓库, 也做去重)
    if not args.dry_run:
        st = prev_state if prev_state.get("last_date") == last_date else {}
        hist = (st.get("history") or [])[-59:]
        rec = {"date": last_date, "state": last["state"], "sub": last["sub"], "pos": pos,
               "expo": expo, "weights": {k: round(v, 4) for k, v in w.items()},
               "close": round(float(last["close"]), 2), "title": title, "changed": bool(changed),
               "pushed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        if not hist or hist[-1].get("date") != last_date:
            hist.append(rec)
        else:
            hist[-1] = rec
        state = {"last_date": last_date, "state": last["state"], "sub": last["sub"], "title": title,
                 "tier": tier, "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                 "history": hist}
        json.dump(state, open(STATE_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("[state] 已写入 state.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())