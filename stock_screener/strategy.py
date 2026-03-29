"""
信号生成模块
- 基本面过滤：筛出候选股票池
- 技术面信号：每日判断买入/卖出信号
- 动量排名：月度动量选股
"""
import numpy as np
import pandas as pd
from config import FUNDAMENTAL, TECHNICAL, RISK


def filter_fundamentals(df_fund: pd.DataFrame) -> pd.DataFrame:
    """
    基本面过滤，返回通过筛选的股票代码列表
    """
    f = FUNDAMENTAL
    mask = (
        (df_fund["roe"] >= f["roe_min"]) &
        (df_fund["profit_growth"] >= f["profit_growth_min"]) &
        (df_fund["debt_ratio"] <= f["debt_ratio_max"]) &
        (df_fund["market_cap"] >= f["market_cap_min"]) &
        (df_fund["pe"] <= f["pe_max"]) &
        (df_fund["pe"] > 0)
    )
    return df_fund[mask].reset_index(drop=True)


def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算技术指标：MA20、MACD、成交量比
    """
    p = TECHNICAL
    df = df.copy()

    # 均线
    df["ma20"] = df["close"].rolling(p["ma_period"]).mean()

    # MACD
    ema_fast = df["close"].ewm(span=p["macd_fast"], adjust=False).mean()
    ema_slow = df["close"].ewm(span=p["macd_slow"], adjust=False).mean()
    df["dif"]  = ema_fast - ema_slow
    df["dea"]  = df["dif"].ewm(span=p["macd_signal"], adjust=False).mean()
    df["macd"] = (df["dif"] - df["dea"]) * 2

    # 成交量比（当日量 / 20日均量）
    df["vol_ma20"]   = df["volume"].rolling(20).mean()
    df["vol_ratio"]  = df["volume"] / df["vol_ma20"]

    return df


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    逐日生成买卖信号
    buy  = 1：当日收盘满足买入条件
    sell = 1：当日收盘满足卖出条件（技术面，不含止损止盈）
    """
    df = calc_indicators(df)
    p = TECHNICAL

    # 买入条件
    # 1. 收盘价 > MA20 且 MA20 斜率向上
    ma_up   = (df["close"] > df["ma20"]) & (df["ma20"] > df["ma20"].shift(1))
    # 2. MACD 金叉（dif 上穿 dea）或 dif 由负转正
    macd_ok = (
        ((df["dif"] > df["dea"]) & (df["dif"].shift(1) <= df["dea"].shift(1))) |
        ((df["dif"] > 0) & (df["dif"].shift(1) <= 0))
    )
    # 3. 成交量放大
    vol_ok  = df["vol_ratio"] >= p["volume_ratio_min"]

    df["buy_signal"]  = (ma_up & macd_ok & vol_ok).astype(int)

    # 技术面卖出：MA20 死叉（收盘跌破 MA20）
    df["sell_signal"] = (df["close"] < df["ma20"]).astype(int)

    return df


# ── 动量策略 ──────────────────────────────────────────────────

def get_rebalance_dates(all_dates: list, freq: int = 22) -> list:
    """每隔 freq 个交易日生成一个调仓日"""
    dates = sorted(all_dates)
    return [dates[i] for i in range(0, len(dates), freq)]


def rank_momentum(stock_data: dict, rebalance_date, lookback: int = 20, skip: int = 1) -> list:
    """
    在 rebalance_date 当天，计算每只股票过去 lookback 天的收益率并排名。
    skip=1：跳过最近1天（避免短期反转噪音）
    返回按动量从高到低排序的 code 列表。
    """
    scores = {}
    for code, df in stock_data.items():
        sub = df[df["date"] <= rebalance_date].tail(lookback + skip)
        if len(sub) < lookback:
            continue
        # 起点：skip天前，终点：最新
        price_start = sub.iloc[-(lookback + skip)]["close"] if len(sub) > lookback else sub.iloc[0]["close"]
        price_end   = sub.iloc[-(1 + skip)]["close"]
        if price_start <= 0:
            continue
        ret = (price_end - price_start) / price_start
        # 过滤涨幅异常（可能是停牌复牌）
        if ret > 2.0:
            continue
        scores[code] = ret

    return sorted(scores, key=lambda c: scores[c], reverse=True)
