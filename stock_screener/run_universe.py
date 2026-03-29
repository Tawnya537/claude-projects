"""
全A股动量轮动策略
- 股票池：全A股（剔除科创板688xxx、ST股、上市不足180天新股）
- 信号：过去60天涨幅最强的5只
- 调仓：每20个交易日
- 回测区间：2020-2026.03

用法：
    python run_universe.py              # 完整版（首次拉数据需1-2小时）
    python run_universe.py --sample 500 # 先用随机抽样500只测试
"""
import os
import sys
import time
import argparse
import random
import pandas as pd
import numpy as np
import baostock as bs
from tqdm import tqdm
from typing import Dict, List

# 复用现有模块
sys.path.insert(0, os.path.dirname(__file__))
from config import INITIAL_CAPITAL
from data_fetcher import _cache_path_csv, _query_daily_bs
from backtest import Position, Trade
from report import plot_equity, save_excel, print_stats
from data_fetcher import get_benchmark

BACKTEST_START = "20200101"
BACKTEST_END   = "20260321"
CACHE_DIR      = os.path.join(os.path.dirname(__file__), "cache")


# ── Step 1: 获取全市场股票列表 ────────────────────────────────

def get_universe() -> pd.DataFrame:
    """
    获取全A股股票列表（含代码、名称）
    过滤：科创板(688xxx)、ST股、北交所
    新股过滤由回测引擎的 min_history 参数负责，此处无需查 IPO 日期
    """
    cache = os.path.join(CACHE_DIR, "universe_list.csv")
    if os.path.exists(cache):
        df = pd.read_csv(cache, dtype={"code_short": str})
        print(f"   使用缓存股票列表：{len(df)} 只")
        return df

    print("   正在从 baostock 拉取全市场股票列表...")
    lg = bs.login()

    # 取几个关键日期的股票集合，合并去重（覆盖不同时期的上市股票）
    all_stocks = {}
    for day in ["2020-01-02", "2022-01-04", "2024-01-02", "2026-01-02"]:
        rs = bs.query_all_stock(day=day)
        while rs.error_code == "0" and rs.next():
            row  = rs.get_row_data()
            code = row[0]   # e.g. "sh.600519"
            name = row[2] if len(row) > 2 else ""
            all_stocks[code] = name

    bs.logout()

    records = []
    for code, name in all_stocks.items():
        short = code.split(".")[1]
        records.append({"code": code, "code_short": short, "name": name})

    df = pd.DataFrame(records)

    # 过滤规则（新股由回测引擎 min_history 过滤，这里不查IPO日期）
    df = df[~df["code_short"].str.startswith("688")]               # 剔除科创板
    df = df[~df["code_short"].str.startswith(("83", "87", "43"))] # 剔除北交所
    df = df[~df["code_short"].str.startswith("4")]                 # 剔除三板
    df = df[~df["name"].str.contains(r"ST|退", na=False)]          # 剔除ST和退市
    # 只保留主板代码（0/3/6开头）
    df = df[df["code_short"].str.match(r"^(0|3|6)\d{5}$")]
    df = df.drop_duplicates("code_short").reset_index(drop=True)

    df.to_csv(cache, index=False)
    print(f"   全市场股票：{len(df)} 只（已过滤科创板/ST/北交所）")
    return df


# ── Step 2: 批量拉取日线（单 baostock session）────────────────

def batch_fetch_universe(
    codes: List[str],
    start: str,
    end: str,
) -> Dict[str, pd.DataFrame]:
    """
    批量拉取日线，保持单个 baostock 会话，效率更高
    返回 {code_short: DataFrame}
    """
    result    = {}
    to_fetch  = []

    for code in codes:
        path = _cache_path_csv(f"bs_{code}_{start}_{end}")
        if os.path.exists(path):
            df = pd.read_csv(path, parse_dates=["date"])
            if not df.empty:
                result[code] = df
        else:
            to_fetch.append(code)

    if to_fetch:
        print(f"   需拉取 {len(to_fetch)} 只（已缓存 {len(result)} 只）")
        lg = bs.login()
        if lg.error_code != "0":
            print(f"[!] baostock 登录失败: {lg.error_msg}")
            return result

        for code in tqdm(to_fetch, desc="拉取日线"):
            try:
                df = _query_daily_bs(code, start, end)
                if not df.empty:
                    path = _cache_path_csv(f"bs_{code}_{start}_{end}")
                    df.to_csv(path, index=False)
                    result[code] = df
            except Exception as e:
                pass   # 静默跳过个别失败

        bs.logout()

    return result


# ── Step 3: 全市场动量回测引擎 ───────────────────────────────

class UniverseMomentumBacktest:
    """
    全市场动量轮动：每20个交易日买入60日涨幅前N名
    新股过滤：当前可用数据少于 min_history 天则不参与排名
    """
    def __init__(
        self,
        stock_data: Dict[str, pd.DataFrame],
        initial_capital: float = INITIAL_CAPITAL,
        top_n: int = 5,
        lookback: int = 60,
        rebalance_freq: int = 20,
        stop_loss_pct: float = 0.10,
        min_history: int = 180,        # 新股过滤：至少上市180个交易日
    ):
        self.stock_data      = stock_data
        self.capital         = initial_capital
        self.initial_capital = initial_capital
        self.top_n           = top_n
        self.lookback        = lookback
        self.rebalance_freq  = rebalance_freq
        self.stop_loss_pct   = stop_loss_pct
        self.min_history     = min_history
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade]             = []
        self.equity_curve: List[dict]        = []
        self.commission = 0.00025
        self.stamp_duty = 0.001

    def _buy_cost(self, price, shares):
        return price * shares * (1 + self.commission)

    def _sell_proceeds(self, price, shares):
        return price * shares * (1 - self.commission - self.stamp_duty)

    def _max_shares(self, price, budget):
        raw = int(budget / (price * (1 + self.commission)))
        return (raw // 100) * 100

    def _portfolio_value(self, prices):
        return self.capital + sum(
            prices.get(c, p.cost_per_share) * p.shares
            for c, p in self.positions.items()
        )

    def _close_position(self, code, price, today, reason):
        pos = self.positions.pop(code)
        pnl_pct  = (price - pos.cost_per_share) / pos.cost_per_share
        proceeds = self._sell_proceeds(price, pos.shares)
        self.capital += proceeds
        self.trades.append(Trade(
            code=code, entry_date=pos.entry_date,
            entry_price=pos.cost_per_share, shares=pos.shares,
            cost=pos.cost_per_share * pos.shares,
            exit_date=today, exit_price=price,
            pnl=proceeds - pos.cost_per_share * pos.shares,
            pnl_pct=pnl_pct, reason=reason,
        ))

    def _rank_momentum(self, today) -> List[str]:
        """计算60日动量，过滤新股，返回由高到低排序的代码列表（基于价格矩阵，向量化）"""
        pm = self._price_matrix
        idx = pm.index.get_loc(today)

        # 新股过滤：today之前至少有 min_history 行数据
        hist_count = (idx + 1)   # 当前行在矩阵中的序号（0-based）

        # 取 lookback+1 行窗口
        start_idx = max(0, idx - self.lookback)
        window = pm.iloc[start_idx: idx + 1]   # shape: (lookback+1, n_stocks)

        if len(window) < self.lookback:
            return []

        p_start = window.iloc[0]
        p_end   = window.iloc[-1]

        # 向量化计算动量
        ret = (p_end - p_start) / p_start

        # 过滤：两端必须有数据，涨幅在合理范围，每只股票必须有足够历史
        valid_codes = []
        for code in ret.index:
            if pd.isna(ret[code]):
                continue
            if ret[code] > 3.0 or ret[code] < -0.9:
                continue
            # 新股过滤：今天是该股第 (idx - first_valid_idx + 1) 个交易日
            first_idx = self._first_valid.get(code, 0)
            trading_days_listed = idx - first_idx + 1
            if trading_days_listed < self.min_history:
                continue
            valid_codes.append(code)

        ret_valid = ret[valid_codes].dropna()
        return ret_valid.sort_values(ascending=False).index.tolist()

    def _build_price_matrix(self):
        """预先构建日期×股票的收盘价矩阵，大幅加速逐日查询"""
        frames = []
        for code, df in self.stock_data.items():
            tmp = df[["date", "close"]].copy()
            tmp["code"] = code
            frames.append(tmp)
        combined = pd.concat(frames, ignore_index=True)
        self._price_matrix = combined.pivot(index="date", columns="code", values="close")
        self._price_matrix.sort_index(inplace=True)

        # 预计算每只股票首个有效数据的行序号（用于新股过滤）
        pm = self._price_matrix
        self._first_valid = {}
        for code in pm.columns:
            first_notna = pm[code].first_valid_index()
            if first_notna is not None:
                self._first_valid[code] = pm.index.get_loc(first_notna)

    def run(self) -> "UniverseMomentumBacktest":
        self._build_price_matrix()
        all_dates = list(self._price_matrix.index)
        rebalance_dates = set(
            all_dates[i] for i in range(0, len(all_dates), self.rebalance_freq)
        )

        for i, today in enumerate(all_dates):
            # 进度输出
            if i % 250 == 0:
                pct = i / len(all_dates) * 100
                print(f"   进度 {pct:.0f}%  日期 {str(today)[:10]}  持仓 {len(self.positions)}只"
                      f"  现金 ¥{self.capital:,.0f}")

            row = self._price_matrix.loc[today]
            day_prices = row.dropna().to_dict()

            # 每日止损
            for code in list(self.positions):
                if code not in day_prices:
                    continue
                price   = day_prices[code]
                pos     = self.positions[code]
                pnl_pct = (price - pos.cost_per_share) / pos.cost_per_share
                if pnl_pct <= -self.stop_loss_pct:
                    self._close_position(code, price, today, "止损")

            # 月度调仓
            if today in rebalance_dates:
                ranked = self._rank_momentum(today)
                target = set(ranked[:self.top_n])

                # 卖出跌出排名的持仓
                for code in list(self.positions):
                    if code not in target:
                        price = day_prices.get(code, self.positions[code].cost_per_share)
                        self._close_position(code, price, today, "调仓换股")

                # 买入新入选股票
                budget_each = self.initial_capital / self.top_n
                for code in ranked[:self.top_n]:
                    if code in self.positions or code not in day_prices:
                        continue
                    price  = day_prices[code]
                    budget = min(budget_each, self.capital * 0.95)
                    shares = self._max_shares(price, budget)
                    if shares <= 0:
                        continue
                    cost = self._buy_cost(price, shares)
                    if cost > self.capital:
                        continue
                    self.capital -= cost
                    self.positions[code] = Position(
                        code=code, entry_date=today, entry_price=price,
                        shares=shares, cost_per_share=price, highest_price=price,
                    )

            self.equity_curve.append({
                "date":      today,
                "value":     self._portfolio_value(day_prices),
                "cash":      self.capital,
                "positions": len(self.positions),
            })

        return self

    def stats(self) -> dict:
        trades = [t for t in self.trades if t.pnl is not None]
        if not trades:
            return {"error": "无交易记录"}

        pnls   = [t.pnl for t in trades]
        wins   = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        equity     = pd.DataFrame(self.equity_curve).set_index("date")["value"]
        total_days = (equity.index[-1] - equity.index[0]).days
        years      = max(total_days / 365.0, 0.1)
        final_val  = equity.iloc[-1]
        annualized = (final_val / self.initial_capital) ** (1 / years) - 1

        rolling_max = equity.cummax()
        max_dd      = ((equity - rolling_max) / rolling_max).min()

        daily_ret = equity.pct_change().dropna()
        sharpe    = (daily_ret.mean() * 252 - 0.03) / (daily_ret.std() * np.sqrt(252)) \
                    if daily_ret.std() > 0 else 0

        return {
            "策略":        "全市场动量轮动",
            "股票池":      f"全A股（剔除科创板/ST/新股）",
            "参与排名":    f"~{len(self.stock_data)} 只",
            "信号":        f"60日涨幅前{self.top_n}名",
            "调仓周期":    f"每{self.rebalance_freq}交易日",
            "新股过滤":    f"上市 < {self.min_history} 交易日不参与",
            "止损":        f"{self.stop_loss_pct*100:.0f}%",
            "总交易次数":  len(trades),
            "胜率":        f"{len(wins)/len(trades)*100:.1f}%" if trades else "N/A",
            "平均盈利":    f"¥{np.mean(wins):.0f}" if wins else "N/A",
            "平均亏损":    f"¥{abs(np.mean(losses)):.0f}" if losses else "N/A",
            "盈亏比":      f"{abs(np.mean(wins)/np.mean(losses)):.2f}" if wins and losses else "N/A",
            "总盈亏":      f"¥{sum(pnls):.0f}",
            "最大回撤":    f"{max_dd*100:.1f}%",
            "年化收益率":  f"{annualized*100:.1f}%",
            "夏普比率":    f"{sharpe:.2f}",
            "初始资金":    f"¥{INITIAL_CAPITAL:,}",
            "最终资金":    f"¥{final_val:,.0f}",
        }

    def trade_log(self) -> pd.DataFrame:
        return pd.DataFrame([vars(t) for t in self.trades if t.exit_date])

    def equity_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_curve)


# ── 主流程 ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=0,
                        help="随机抽样N只股票测试（0=全量）")
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print(f"  全A股动量轮动回测（剔除科创板/ST/新股）")
    print(f"  区间：{BACKTEST_START} → {BACKTEST_END}")
    print(f"  初始资金：¥{INITIAL_CAPITAL:,}")
    print(f"{'='*55}\n")

    # Step 1: 股票列表
    print(">> Step 1: 获取全市场股票列表...")
    universe = get_universe()
    codes = universe["code_short"].tolist()
    print(f"   全市场有效股票：{len(codes)} 只")

    if args.sample > 0:
        random.seed(42)
        codes = random.sample(codes, min(args.sample, len(codes)))
        print(f"   随机抽样：{len(codes)} 只（测试模式）")

    # Step 2: 拉取数据
    print(f"\n>> Step 2: 拉取日线数据（共 {len(codes)} 只）...")
    print(f"   首次运行约需 {len(codes)//60} 分钟，后续从缓存加载秒级完成")
    stock_data = batch_fetch_universe(codes, BACKTEST_START, BACKTEST_END)
    # 过滤数据不足的股票
    stock_data = {k: v for k, v in stock_data.items() if len(v) >= 60}
    print(f"   有效股票：{len(stock_data)} 只")

    if not stock_data:
        print("[!] 无有效数据")
        return

    # Step 3: 回测
    print(f"\n>> Step 3: 开始回测...")
    bt = UniverseMomentumBacktest(
        stock_data      = stock_data,
        initial_capital = INITIAL_CAPITAL,
        top_n           = 5,
        lookback        = 60,
        rebalance_freq  = 20,
        stop_loss_pct   = 0.10,
        min_history     = 180,
    )
    bt.run()

    # Step 4: 报告
    stats      = bt.stats()
    trade_log  = bt.trade_log()
    equity_df  = bt.equity_df()
    benchmark  = get_benchmark(BACKTEST_START, BACKTEST_END)

    print_stats(stats)
    plot_equity(equity_df, stats, benchmark)
    save_excel(trade_log, stats, equity_df)

    if not trade_log.empty:
        print("\n>> 最近 10 笔交易：")
        cols = ["code", "entry_date", "entry_price", "exit_date",
                "exit_price", "pnl_pct", "reason"]
        print(trade_log[cols].tail(10).to_string(index=False))

        print("\n>> 历史上入选次数最多的股票（动量王者）：")
        top_codes = trade_log["code"].value_counts().head(15)
        for code, cnt in top_codes.items():
            print(f"   {code}  入选 {cnt} 次")


if __name__ == "__main__":
    main()
