"""
可转债数据获取模块
- 获取可转债列表及基本面筛选
- 获取历史价格数据（akshare bond_zh_hs_cov_daily）
"""
import os
import time
import pandas as pd
import akshare as ak
from tqdm import tqdm

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def _bond_symbol(code: str) -> str:
    """根据债券代码生成 akshare 所需的市场前缀"""
    c = str(code)
    if c.startswith(("11",)):   # 110xxx / 113xxx / 118xxx → 上交所
        return f"sh{c}"
    return f"sz{c}"             # 123xxx / 127xxx / 128xxx → 深交所


def get_bond_list(
    max_price: float = 130.0,
    max_premium: float = 40.0,
    min_rating: str = "AA-",
) -> pd.DataFrame:
    """
    获取当前可转债列表，并按基本面条件筛选
    返回列：债券代码, 债券简称, 正股代码, 正股简称, 债现价, 转股溢价率, 信用评级
    """
    cache = os.path.join(CACHE_DIR, "bond_list.csv")
    # 可转债列表每天更新，缓存1天
    if os.path.exists(cache):
        age = time.time() - os.path.getmtime(cache)
        if age < 86400:
            df = pd.read_csv(cache, dtype={"债券代码": str})
            return _filter_bonds(df, max_price, max_premium, min_rating)

    print("   正在拉取可转债列表...")
    df = ak.bond_zh_cov()
    df["债券代码"] = df["债券代码"].astype(str).str.zfill(6)
    df.to_csv(cache, index=False)
    return _filter_bonds(df, max_price, max_premium, min_rating)


RATING_ORDER = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB"]

def _filter_bonds(df: pd.DataFrame, max_price, max_premium, min_rating) -> pd.DataFrame:
    df = df.copy()
    df["债现价"]    = pd.to_numeric(df["债现价"],    errors="coerce")
    df["转股溢价率"] = pd.to_numeric(df["转股溢价率"], errors="coerce")

    min_idx = RATING_ORDER.index(min_rating) if min_rating in RATING_ORDER else len(RATING_ORDER)

    def rating_ok(r):
        r = str(r).strip()
        return r in RATING_ORDER and RATING_ORDER.index(r) <= min_idx

    mask = (
        (df["债现价"] > 85) &              # 排除过度折价（可能违约风险）
        (df["债现价"] < max_price) &       # 排除溢价过高
        (df["转股溢价率"] < max_premium) & # 排除转股溢价过高
        (df["转股溢价率"] > -10) &         # 排除数据异常
        (df["信用评级"].apply(rating_ok))  # 评级门槛
    )
    return df[mask].reset_index(drop=True)


def get_bond_daily(code: str, start: str, end: str) -> pd.DataFrame:
    """
    获取单只可转债历史日线
    返回列：date, open, high, low, close, volume
    """
    key  = f"bond_{code}_{start}_{end}"
    path = os.path.join(CACHE_DIR, f"{key}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["date"])
        return df

    try:
        symbol = _bond_symbol(code)
        df = ak.bond_zh_hs_cov_daily(symbol=symbol)
        if df is None or df.empty:
            return pd.DataFrame()

        df["date"] = pd.to_datetime(df["date"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        s = pd.to_datetime(start)
        e = pd.to_datetime(end)
        df = df[(df["date"] >= s) & (df["date"] <= e)]
        df = df.sort_values("date").reset_index(drop=True)

        if not df.empty:
            df.to_csv(path, index=False)
        return df
    except Exception as ex:
        return pd.DataFrame()


def batch_get_bonds(codes: list, start: str, end: str, delay: float = 0.2) -> dict:
    """批量获取可转债历史价格，带进度条"""
    result = {}
    for code in tqdm(codes, desc="拉取可转债"):
        df = get_bond_daily(code, start, end)
        if len(df) >= 30:          # 至少30个交易日才纳入
            result[code] = df
        time.sleep(delay)
    return result
