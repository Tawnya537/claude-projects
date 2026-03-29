"""
可转债轮动回测引擎

策略逻辑：
  每月调仓日：
  1. 计算池内所有债券过去 N 天的价格动量
  2. 持有动量最强的 top_n 只
  3. 若债现价 > exit_price（如150元），强制卖出（此时转股溢价过高，期权价值消耗完）
  4. 止损：债价跌破买入价 stop_loss_pct 则卖出

与股票策略的关键区别：
  - 可转债有"债底"（纯债价值），下跌有支撑，不会归零
  - 最小交易单位：1张（100元面值），无需按手取整
  - 无印花税，手续费低
  - 到期还本付息保护（持有到期不亏本）
"""
import pandas as pd
import numpy as np
from typing import Dict, List
from dataclasses import dataclass


@dataclass
class BondPosition:
    code: str
    name: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int          # 张数
    cost_per_share: float
    highest_price: float = 0.0


@dataclass
class BondTrade:
    code: str
    name: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    exit_date: pd.Timestamp = None
    exit_price: float = None
    pnl: float = None
    pnl_pct: float = None
    reason: str = ""


class ConvertibleBondBacktest:
    def __init__(
        self,
        bond_data: Dict[str, pd.DataFrame],   # {code: df}
        bond_names: Dict[str, str],            # {code: name}
        initial_capital: float = 100_000,
        top_n: int = 10,
        lookback: int = 20,
        rebalance_freq: int = 22,
        stop_loss_pct: float = 0.10,
        exit_price: float = 150.0,            # 超过此价格强制止盈
        benchmark_df: pd.DataFrame = None,    # 市场过滤（可选）
    ):
        self.bond_data       = bond_data
        self.bond_names      = bond_names
        self.capital         = initial_capital
        self.initial_capital = initial_capital
        self.top_n           = top_n
        self.lookback        = lookback
        self.rebalance_freq  = rebalance_freq
        self.stop_loss_pct   = stop_loss_pct
        self.exit_price      = exit_price
        self.positions: Dict[str, BondPosition] = {}
        self.trades: List[BondTrade]             = []
        self.equity_curve: List[dict]            = []

        self.use_filter = benchmark_df is not None
        if self.use_filter:
            bm = benchmark_df.copy()
            bm["date"] = pd.to_datetime(bm["date"])
            self.benchmark = bm.set_index("date")["close"]

        self.commission = 0.0001   # 可转债手续费约0.01%

    def _buy_cost(self, price, shares):
        return price * shares * (1 + self.commission)

    def _sell_proceeds(self, price, shares):
        return price * shares * (1 - self.commission)   # 无印花税

    def _max_shares(self, price, budget):
        """可转债：最小1张，不需要手的整数倍"""
        return max(1, int(budget / (price * (1 + self.commission))))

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
        self.trades.append(BondTrade(
            code=code, name=pos.name,
            entry_date=pos.entry_date, entry_price=pos.cost_per_share,
            shares=pos.shares,
            exit_date=today, exit_price=price,
            pnl=proceeds - pos.cost_per_share * pos.shares,
            pnl_pct=pnl_pct, reason=reason,
        ))

    def _momentum_rank(self, date) -> List[str]:
        """计算当日各债券的动量分，返回由高到低排列的代码列表"""
        scores = {}
        for code, df in self.bond_data.items():
            sub = df[df["date"] <= date].tail(self.lookback + 1)
            if len(sub) < self.lookback:
                continue
            p_start = sub.iloc[0]["close"]
            p_end   = sub.iloc[-1]["close"]
            if p_start <= 0:
                continue
            # 过滤异常价格（停牌或数据错误）
            if p_end > 300 or p_end < 50:
                continue
            scores[code] = (p_end - p_start) / p_start
        return sorted(scores, key=lambda c: scores[c], reverse=True)

    def _market_is_bull(self, date) -> bool:
        past = self.benchmark[self.benchmark.index <= date].tail(23)
        if len(past) < 2:
            return True
        return (past.iloc[-1] - past.iloc[0]) / past.iloc[0] > 0

    def run(self) -> "ConvertibleBondBacktest":
        all_dates = sorted(set(
            d for df in self.bond_data.values() for d in df["date"]
        ))
        # 每 rebalance_freq 个交易日调仓一次
        rebalance_dates = set(
            all_dates[i] for i in range(0, len(all_dates), self.rebalance_freq)
        )
        in_market = True

        for today in all_dates:
            # 今日各债价格
            day_prices = {
                code: df[df["date"] == today].iloc[0]["close"]
                for code, df in self.bond_data.items()
                if not df[df["date"] == today].empty
            }

            # ── 每日检查止损 & 强制止盈 ─────────────────────────
            for code in list(self.positions):
                if code not in day_prices:
                    continue
                price = day_prices[code]
                pos   = self.positions[code]
                pnl   = (price - pos.cost_per_share) / pos.cost_per_share

                if pnl <= -self.stop_loss_pct:
                    self._close_position(code, price, today, "止损")
                elif price >= self.exit_price:
                    self._close_position(code, price, today, f"强制止盈(>{self.exit_price}元)")

            # ── 月度调仓 ─────────────────────────────────────────
            if today in rebalance_dates:
                if self.use_filter and not self._market_is_bull(today):
                    if self.positions:
                        print(f"   [{today.date()}] 市场偏空 → 空仓")
                    for code in list(self.positions):
                        price = day_prices.get(code, self.positions[code].cost_per_share)
                        self._close_position(code, price, today, "熊市空仓")
                    in_market = False
                else:
                    in_market = True
                    ranked = self._momentum_rank(today)
                    target = set(ranked[:self.top_n])

                    # 卖出不在目标池的
                    for code in list(self.positions):
                        if code not in target:
                            price = day_prices.get(code, self.positions[code].cost_per_share)
                            self._close_position(code, price, today, "调仓换债")

                    # 买入新入选的
                    budget_each = self.initial_capital / self.top_n
                    for code in ranked[:self.top_n]:
                        if code in self.positions or code not in day_prices:
                            continue
                        price  = day_prices[code]
                        if price >= self.exit_price:   # 已涨太高，跳过
                            continue
                        budget = min(budget_each, self.capital * 0.95)
                        shares = self._max_shares(price, budget)
                        cost   = self._buy_cost(price, shares)
                        if cost > self.capital or shares <= 0:
                            continue
                        self.capital -= cost
                        self.positions[code] = BondPosition(
                            code=code,
                            name=self.bond_names.get(code, code),
                            entry_date=today,
                            entry_price=price,
                            shares=shares,
                            cost_per_share=price,
                            highest_price=price,
                        )

            # ── 记录净值 ──────────────────────────────────────────
            self.equity_curve.append({
                "date":      today,
                "value":     self._portfolio_value(day_prices),
                "cash":      self.capital,
                "positions": len(self.positions),
                "in_market": in_market,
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
        sharpe    = (daily_ret.mean() * 252 - 0.03) / (daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0

        reason_counts = {}
        for t in trades:
            reason_counts[t.reason] = reason_counts.get(t.reason, 0) + 1

        return {
            "策略":       "可转债动量轮动",
            "持仓数量":    f"Top {self.top_n}",
            "动量回看":    f"{self.lookback}日",
            "调仓周期":    f"每{self.rebalance_freq}交易日",
            "止损线":      f"{self.stop_loss_pct*100:.0f}%",
            "强制止盈线":  f"{self.exit_price}元",
            "债券池大小":  f"{len(self.bond_data)}只",
            "总交易次数":  len(trades),
            "胜率":        f"{len(wins)/len(trades)*100:.1f}%",
            "平均盈利":    f"¥{np.mean(wins):.0f}" if wins else "N/A",
            "平均亏损":    f"¥{abs(np.mean(losses)):.0f}" if losses else "N/A",
            "盈亏比":      f"{abs(np.mean(wins)/np.mean(losses)):.2f}" if wins and losses else "N/A",
            "总盈亏":      f"¥{sum(pnls):.0f}",
            "最大回撤":    f"{max_dd*100:.1f}%",
            "年化收益率":  f"{annualized*100:.1f}%",
            "夏普比率":    f"{sharpe:.2f}",
            "初始资金":    f"¥{self.initial_capital:,.0f}",
            "最终资金":    f"¥{final_val:,.0f}",
            "出场原因":    str(reason_counts),
        }

    def trade_log(self) -> pd.DataFrame:
        return pd.DataFrame([vars(t) for t in self.trades if t.exit_date])

    def equity_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_curve)
