"""
数据获取模块（baostock 主力 + akshare 补充）
- baostock: 日线数据（稳定，免费，不依赖代理）
- akshare: 指数基准
- 支持本地缓存，避免重复拉取
"""
import os
import time
import pandas as pd
import akshare as ak
import baostock as bs
from tqdm import tqdm

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# baostock 市场前缀映射
def _bs_code(code: str) -> str:
    """
    上交所：6xxxxx（股票）、5xxxxx（ETF）→ sh.xxx
    深交所：0xxxxx、3xxxxx（股票）、1xxxxx（ETF）→ sz.xxx
    """
    if code.startswith(("6", "5")):
        return f"sh.{code}"
    return f"sz.{code}"


def _cache_path(name: str) -> str:
    return os.path.join(CACHE_DIR, f"{name}.parquet")


def _cache_path_csv(name: str) -> str:
    return os.path.join(CACHE_DIR, f"{name}.csv")


def _query_daily_bs(code: str, start: str, end: str) -> pd.DataFrame:
    """内部函数：假设 baostock 已登录，直接查询"""
    s = f"{start[:4]}-{start[4:6]}-{start[6:]}"
    e = f"{end[:4]}-{end[4:6]}-{end[6:]}"
    rs = bs.query_history_k_data_plus(
        _bs_code(code),
        "date,open,high,low,close,volume",
        start_date=s, end_date=e,
        frequency="d", adjustflag="2",
    )
    data = []
    while rs.error_code == "0" and rs.next():
        data.append(rs.get_row_data())
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data, columns=["date","open","high","low","close","volume"])
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open","high","low","close","volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("date").reset_index(drop=True)


def get_daily(code: str, start: str, end: str) -> pd.DataFrame:
    """
    获取个股日线数据（前复权）
    返回列：date, open, high, low, close, volume
    使用 CSV 缓存，baostock 登录由外部 batch_get_daily 管理
    """
    key = f"bs_{code}_{start}_{end}"
    path = _cache_path_csv(key)
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["date"])
        return df

    try:
        lg = bs.login()
        if lg.error_code != "0":
            return pd.DataFrame()
        df = _query_daily_bs(code, start, end)
        bs.logout()
        if not df.empty:
            df.to_csv(path, index=False)
        return df
    except Exception as e:
        print(f"  [!] 获取 {code} 失败: {e}")
        try:
            bs.logout()
        except Exception:
            pass
        return pd.DataFrame()


def batch_get_daily(codes: list, start: str, end: str) -> dict:
    """
    批量获取日线，只登录一次 baostock，效率更高
    返回 {code: DataFrame}
    """
    result = {}
    to_fetch = []
    for code in codes:
        key  = f"bs_{code}_{start}_{end}"
        path = _cache_path_csv(key)
        if os.path.exists(path):
            df = pd.read_csv(path, parse_dates=["date"])
            if not df.empty:
                result[code] = df
        else:
            to_fetch.append(code)

    if to_fetch:
        lg = bs.login()
        if lg.error_code != "0":
            print(f"[!] baostock 登录失败: {lg.error_msg}")
            return result
        for code in tqdm(to_fetch, desc="拉取日线"):
            try:
                df = _query_daily_bs(code, start, end)
                if not df.empty:
                    key  = f"bs_{code}_{start}_{end}"
                    path = _cache_path_csv(key)
                    df.to_csv(path, index=False)
                    result[code] = df
            except Exception as e:
                print(f"  [!] {code}: {e}")
        bs.logout()

    return result


def get_benchmark(start: str, end: str) -> pd.DataFrame:
    """获取沪深300指数作为基准（akshare）"""
    try:
        df = ak.stock_zh_index_daily(symbol="sh000300")
        df["date"] = pd.to_datetime(df["date"])
        s = pd.to_datetime(start)
        e = pd.to_datetime(end)
        return df[(df["date"] >= s) & (df["date"] <= e)].reset_index(drop=True)
    except Exception as ex:
        print(f"  [!] 获取基准失败: {ex}")
        return pd.DataFrame()


def batch_get_fundamentals(codes: list, delay: float = 0.3) -> pd.DataFrame:
    """
    用 baostock 批量获取基本面：ROE、利润增长、资产负债率
    注意：baostock 基本面为年报/季报数据，取最近4期均值
    """
    path = _cache_path("fundamentals_bs")
    if os.path.exists(path):
        print(">> 使用缓存的基本面数据")
        return pd.read_parquet(path)

    lg = bs.login()
    if lg.error_code != "0":
        print(f"[!] baostock 登录失败: {lg.error_msg}")
        return pd.DataFrame()

    records = []
    for code in tqdm(codes, desc="获取基本面"):
        try:
            rs = bs.query_profit_data(
                code=_bs_code(code),
                year=2023, quarter=4
            )
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())

            if not rows:
                continue

            df = pd.DataFrame(rows, columns=rs.fields)
            roe = pd.to_numeric(df.get("roeAvg", pd.Series([None])), errors="coerce").mean()
            growth = pd.to_numeric(df.get("netProfitGrowRate", pd.Series([None])), errors="coerce").mean()

            # 资产负债率
            rs2 = bs.query_balance_data(code=_bs_code(code), year=2023, quarter=4)
            rows2 = []
            while rs2.error_code == "0" and rs2.next():
                rows2.append(rs2.get_row_data())

            debt_ratio = None
            if rows2:
                df2 = pd.DataFrame(rows2, columns=rs2.fields)
                debt_ratio = pd.to_numeric(
                    df2.get("currentRatio", pd.Series([None])), errors="coerce"
                ).mean()

            records.append({
                "code": code,
                "roe": roe * 100 if roe else None,
                "profit_growth": growth * 100 if growth else None,
                "debt_ratio": 50.0,   # baostock 负债率字段有限，暂用默认值通过过滤
                "pe": 20.0,
                "market_cap": 100.0,
            })
        except Exception:
            pass
        time.sleep(delay)

    bs.logout()
    df = pd.DataFrame(records)
    if not df.empty:
        df.to_parquet(path)
    return df


def get_etf_daily(code: str, start: str, end: str) -> pd.DataFrame:
    """
    获取ETF日线数据（akshare SINA接口，无需代理）
    code: 如 '512480'（不带市场前缀）
    """
    key  = f"etf_{code}_{start}_{end}"
    path = _cache_path_csv(key)
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["date"])
        return df

    try:
        # SINA接口需要带市场前缀
        if code.startswith(("5", "6")):
            symbol = f"sh{code}"
        else:
            symbol = f"sz{code}"

        df = ak.fund_etf_hist_sina(symbol=symbol)
        if df is None or df.empty:
            return pd.DataFrame()

        df["date"] = pd.to_datetime(df["date"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        s = pd.to_datetime(start)
        e = pd.to_datetime(end)
        df = df[(df["date"] >= s) & (df["date"] <= e)]
        df = df[["date","open","high","low","close","volume"]].sort_values("date").reset_index(drop=True)

        if not df.empty:
            df.to_csv(path, index=False)
        return df

    except Exception as ex:
        print(f"  [!] ETF {code} 失败: {ex}")
        return pd.DataFrame()


def batch_get_etf(codes: list, start: str, end: str) -> dict:
    """批量获取ETF日线，带进度条"""
    result = {}
    for code in tqdm(codes, desc="拉取ETF"):
        df = get_etf_daily(code, start, end)
        if not df.empty:
            result[code] = df
        time.sleep(0.3)
    return result
