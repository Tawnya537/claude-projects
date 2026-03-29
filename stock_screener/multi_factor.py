"""
多因子选股模型
四个因子全部基于价格数据，无财务数据时间错位风险

因子说明：
  momentum  - 过去60日涨幅（跳过最近5天，避免短期反转噪音）
  quality   - 过去120日上涨天数占比（衡量趋势一致性）
  value     - 当前价 / 52周最高价（越低越便宜）
  lowvol    - 过去30日日收益率标准差（越低越稳定）

评分流程：
  1. 每个因子在全池内做百分位排名（0=最差, 1=最好）
  2. 加权求和得综合分
  3. 取综合分前 top_pct 的股票建仓
"""
import pandas as pd
import numpy as np


# 默认因子权重
DEFAULT_WEIGHTS = {
    "momentum": 0.30,
    "quality":  0.25,
    "value":    0.25,
    "lowvol":   0.20,
}


def _momentum(df: pd.DataFrame, date, lookback: int = 60, skip: int = 5):
    sub = df[df["date"] <= date].tail(lookback + skip)
    if len(sub) < lookback + skip:
        return None
    price_end   = sub.iloc[-(skip + 1)]["close"]
    price_start = sub.iloc[0]["close"]
    if price_start <= 0:
        return None
    return (price_end - price_start) / price_start


def _quality(df: pd.DataFrame, date, window: int = 120):
    sub = df[df["date"] <= date].tail(window + 1)
    if len(sub) < 60:
        return None
    rets = sub["close"].pct_change().dropna()
    return float((rets > 0).sum()) / len(rets)


def _value(df: pd.DataFrame, date, window: int = 252):
    """当前价 / 52周最高价；值越低=越便宜=越好（取负让高分=便宜）"""
    sub = df[df["date"] <= date].tail(window)
    if len(sub) < 60:
        return None
    current  = sub.iloc[-1]["close"]
    high_52w = sub["high"].max()
    if high_52w <= 0:
        return None
    return -(current / high_52w)   # 取负：越便宜越高分


def _lowvol(df: pd.DataFrame, date, window: int = 30):
    """日收益率标准差；越低越好（取负）"""
    sub = df[df["date"] <= date].tail(window + 1)
    if len(sub) < 15:
        return None
    std = sub["close"].pct_change().dropna().std()
    if std == 0 or np.isnan(std):
        return None
    return -std   # 取负：波动越小越高分


def score_universe(
    stock_data: dict,
    date,
    weights: dict = None,
) -> pd.DataFrame:
    """
    对全池股票打综合分，返回按综合分降序排列的 DataFrame。
    列：code, momentum, quality, value, lowvol, composite
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    records = {}
    for code, df in stock_data.items():
        m   = _momentum(df, date)
        q   = _quality(df, date)
        v   = _value(df, date)
        lv  = _lowvol(df, date)
        if None in (m, q, v, lv):
            continue
        records[code] = {"momentum": m, "quality": q, "value": v, "lowvol": lv}

    if not records:
        return pd.DataFrame()

    df_raw = pd.DataFrame(records).T

    # 百分位排名（每因子 0~1，1=最好）
    df_rank = df_raw.rank(pct=True)

    # 综合分
    df_rank["composite"] = (
        df_rank["momentum"] * weights["momentum"] +
        df_rank["quality"]  * weights["quality"]  +
        df_rank["value"]    * weights["value"]     +
        df_rank["lowvol"]   * weights["lowvol"]
    )

    # 附上原始因子值，便于分析
    df_rank["mom_raw"]  = df_raw["momentum"]
    df_rank["qual_raw"] = df_raw["quality"]
    df_rank["val_raw"]  = df_raw["value"]
    df_rank["vol_raw"]  = df_raw["lowvol"]

    df_rank.index.name = "code"
    return df_rank.sort_values("composite", ascending=False).reset_index()
