"""
回测引擎
- 模拟真实 T+1 规则
- 分批止盈 + 移动止损
- 统计胜率、盈亏比、最大回撤、年化收益
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict
from config import INITIAL_CAPITAL, RISK


@dataclass
class Trade:
    code: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    cost: float          # 总买入成本（含手续费）
    exit_date: pd.Timestamp = None
    exit_price: float = None
    pnl: float = None    # 盈亏金额
    pnl_pct: float = None
    reason: str = ""     # 出场原因


@dataclass
class Position:
    code: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int          # 当前持仓股数（分批出后会减少）
    cost_per_share: float
    highest_price: float = 0.0
    tp1_done: bool = False   # 第一批止盈是否已执行
    tp2_done: bool = False


class Backtest:
    def __init__(self, stock_data: Dict[str, pd.DataFrame], initial_capital: float = INITIAL_CAPITAL):
        """
        stock_data: {code: df_with_signals}，df 需含 date/open/high/low/close/buy_signal/sell_signal
        """
        self.stock_data = stock_data
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[dict] = []

        # 手续费：买卖各 0.025%，印花税卖出 0.1%
        self.commission = 0.00025
        self.stamp_duty = 0.001

    # ── 内部工具 ──────────────────────────────────────────────

    def _buy_cost(self, price: float, shares: int) -> float:
        return price * shares * (1 + self.commission)

    def _sell_proceeds(self, price: float, shares: int) -> float:
        return price * shares * (1 - self.commission - self.stamp_duty)

    def _max_shares(self, price: float, budget: float) -> int:
        """按预算计算可买最大手数（A 股 100 股/手）"""
        raw = int(budget / (price * (1 + self.commission)))
        return (raw // 100) * 100

    def _portfolio_value(self, prices: Dict[str, float]) -> float:
        val = self.capital
        for code, pos in self.positions.items():
            val += prices.get(code, pos.cost_per_share) * pos.shares
        return val

    # ── 主循环 ────────────────────────────────────────────────

    def run(self) -> "Backtest":
        # 收集所有交易日
        all_dates = sorted(set(
            date for df in self.stock_data.values()
            for date in df["date"]
        ))

        for today in all_dates:
            day_prices = {}
            day_data   = {}
            for code, df in self.stock_data.items():
                row = df[df["date"] == today]
                if not row.empty:
                    r = row.iloc[0]
                    day_prices[code] = r["close"]
                    day_data[code]   = r

            # 1. 处理持仓（止损 / 止盈 / 技术卖出）
            self._manage_positions(today, day_data, day_prices)

            # 2. 寻找买入信号
            self._find_entries(today, day_data)

            # 3. 记录净值曲线
            portfolio_val = self._portfolio_value(day_prices)
            self.equity_curve.append({
                "date":       today,
                "value":      portfolio_val,
                "cash":       self.capital,
                "positions":  len(self.positions),
            })

        return self

    def _manage_positions(self, today, day_data, day_prices):
        to_close = []

        for code, pos in self.positions.items():
            if code not in day_data:
                continue
            row   = day_data[code]
            price = row["close"]
            low   = row["low"]
            pos.highest_price = max(pos.highest_price, row["high"])

            pnl_pct = (price - pos.cost_per_share) / pos.cost_per_share

            # ── 止损 ─────────────────────────────────
            if pnl_pct <= RISK["stop_loss_pct"]:
                proceeds = self._sell_proceeds(price, pos.shares)
                self.capital += proceeds
                self.trades.append(Trade(
                    code=code, entry_date=pos.entry_date,
                    entry_price=pos.cost_per_share, shares=pos.shares,
                    cost=pos.cost_per_share * pos.shares,
                    exit_date=today, exit_price=price,
                    pnl=proceeds - pos.cost_per_share * pos.shares,
                    pnl_pct=pnl_pct, reason="止损",
                ))
                to_close.append(code)
                continue

            # ── 第一批止盈 +20%，出 1/3 ──────────────
            if not pos.tp1_done and pnl_pct >= RISK["take_profit_1"]:
                sell_shares = max(100, (pos.shares // 3 // 100) * 100)
                proceeds = self._sell_proceeds(price, sell_shares)
                self.capital += proceeds
                pos.shares  -= sell_shares
                pos.tp1_done = True
                self.trades.append(Trade(
                    code=code, entry_date=pos.entry_date,
                    entry_price=pos.cost_per_share, shares=sell_shares,
                    cost=pos.cost_per_share * sell_shares,
                    exit_date=today, exit_price=price,
                    pnl=proceeds - pos.cost_per_share * sell_shares,
                    pnl_pct=pnl_pct, reason="止盈1/3(+20%)",
                ))

            # ── 第二批止盈 +40%，出 1/3 ──────────────
            if not pos.tp2_done and pnl_pct >= RISK["take_profit_2"]:
                sell_shares = max(100, (pos.shares // 2 // 100) * 100)
                proceeds = self._sell_proceeds(price, sell_shares)
                self.capital += proceeds
                pos.shares  -= sell_shares
                pos.tp2_done = True
                self.trades.append(Trade(
                    code=code, entry_date=pos.entry_date,
                    entry_price=pos.cost_per_share, shares=sell_shares,
                    cost=pos.cost_per_share * sell_shares,
                    exit_date=today, exit_price=price,
                    pnl=proceeds - pos.cost_per_share * sell_shares,
                    pnl_pct=pnl_pct, reason="止盈1/3(+40%)",
                ))

            # ── 移动止损（保护剩余仓位）────────────────
            if pos.tp1_done:
                trailing_pct = (price - pos.highest_price) / pos.highest_price
                if trailing_pct <= -RISK["trailing_stop_pct"]:
                    proceeds = self._sell_proceeds(price, pos.shares)
                    self.capital += proceeds
                    self.trades.append(Trade(
                        code=code, entry_date=pos.entry_date,
                        entry_price=pos.cost_per_share, shares=pos.shares,
                        cost=pos.cost_per_share * pos.shares,
                        exit_date=today, exit_price=price,
                        pnl=proceeds - pos.cost_per_share * pos.shares,
                        pnl_pct=pnl_pct, reason="移动止损",
                    ))
                    to_close.append(code)
                    continue

            # ── 技术面卖出信号 ────────────────────────
            if row.get("sell_signal", 0) == 1 and pos.tp1_done:
                proceeds = self._sell_proceeds(price, pos.shares)
                self.capital += proceeds
                self.trades.append(Trade(
                    code=code, entry_date=pos.entry_date,
                    entry_price=pos.cost_per_share, shares=pos.shares,
                    cost=pos.cost_per_share * pos.shares,
                    exit_date=today, exit_price=price,
                    pnl=proceeds - pos.cost_per_share * pos.shares,
                    pnl_pct=pnl_pct, reason="技术卖出",
                ))
                to_close.append(code)

        for code in to_close:
            self.positions.pop(code, None)

    def _find_entries(self, today, day_data):
        r = RISK
        max_pos   = r["max_positions"]
        cash_reserve = self.initial_capital * r["cash_reserve_pct"]
        available_cash = self.capital - cash_reserve

        if len(self.positions) >= max_pos or available_cash <= 0:
            return

        budget_per_stock = self.initial_capital * r["position_pct"]

        for code, row in day_data.items():
            if code in self.positions:
                continue
            if len(self.positions) >= max_pos:
                break
            if row.get("buy_signal", 0) != 1:
                continue

            price  = row["close"]
            budget = min(budget_per_stock, available_cash)
            shares = self._max_shares(price, budget)
            if shares <= 0:
                continue

            cost = self._buy_cost(price, shares)
            if cost > available_cash:
                continue

            self.capital -= cost
            self.positions[code] = Position(
                code=code,
                entry_date=today,
                entry_price=price,
                shares=shares,
                cost_per_share=price,
                highest_price=price,
            )
            available_cash -= cost

    # ── 绩效统计 ──────────────────────────────────────────────

    def stats(self) -> dict:
        trades = [t for t in self.trades if t.pnl is not None]
        if not trades:
            return {"error": "无交易记录"}

        pnls     = [t.pnl for t in trades]
        pnl_pcts = [t.pnl_pct for t in trades]
        wins     = [p for p in pnls if p > 0]
        losses   = [p for p in pnls if p <= 0]

        equity   = pd.DataFrame(self.equity_curve).set_index("date")["value"]
        total_days = (equity.index[-1] - equity.index[0]).days
        years    = total_days / 365.0

        # 最大回撤
        rolling_max = equity.cummax()
        drawdown    = (equity - rolling_max) / rolling_max
        max_dd      = drawdown.min()

        # 年化收益
        final_val   = equity.iloc[-1]
        annualized  = (final_val / self.initial_capital) ** (1 / years) - 1 if years > 0 else 0

        # 夏普比率（简化：无风险利率 3%）
        daily_ret = equity.pct_change().dropna()
        sharpe    = (daily_ret.mean() * 252 - 0.03) / (daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0

        return {
            "总交易次数":    len(trades),
            "胜率":         f"{len(wins)/len(trades)*100:.1f}%",
            "平均盈利":      f"¥{np.mean(wins):.0f}" if wins else "N/A",
            "平均亏损":      f"¥{abs(np.mean(losses)):.0f}" if losses else "N/A",
            "盈亏比":       f"{abs(np.mean(wins)/np.mean(losses)):.2f}" if wins and losses else "N/A",
            "总盈亏":        f"¥{sum(pnls):.0f}",
            "最大回撤":      f"{max_dd*100:.1f}%",
            "年化收益率":    f"{annualized*100:.1f}%",
            "夏普比率":      f"{sharpe:.2f}",
            "初始资金":      f"¥{self.initial_capital:,.0f}",
            "最终资金":      f"¥{final_val:,.0f}",
        }

    def trade_log(self) -> pd.DataFrame:
        return pd.DataFrame([vars(t) for t in self.trades if t.exit_date])

    def equity_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_curve)


# ══════════════════════════════════════════════════════════════
#  动量策略回测引擎
#  逻辑：每隔 rebalance_freq 个交易日，买入动量排名前 N 的股票
#        持仓期间只做止损，不做止盈（让赢家跑）
# ══════════════════════════════════════════════════════════════

class MomentumBacktest:
    def __init__(
        self,
        stock_data: Dict[str, pd.DataFrame],
        initial_capital: float = INITIAL_CAPITAL,
        top_n: int = 5,
        lookback: int = 20,
        rebalance_freq: int = 22,   # 约1个月
        stop_loss_pct: float = 0.10,
    ):
        self.stock_data      = stock_data
        self.capital         = initial_capital
        self.initial_capital = initial_capital
        self.top_n           = top_n
        self.lookback        = lookback
        self.rebalance_freq  = rebalance_freq
        self.stop_loss_pct   = stop_loss_pct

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
        val = self.capital
        for code, pos in self.positions.items():
            val += prices.get(code, pos.cost_per_share) * pos.shares
        return val

    def _close_position(self, code, price, today, reason):
        pos = self.positions[code]
        pnl_pct  = (price - pos.cost_per_share) / pos.cost_per_share
        proceeds = self._sell_proceeds(price, pos.shares)
        self.capital += proceeds
        self.trades.append(Trade(
            code=code,
            entry_date=pos.entry_date,
            entry_price=pos.cost_per_share,
            shares=pos.shares,
            cost=pos.cost_per_share * pos.shares,
            exit_date=today,
            exit_price=price,
            pnl=proceeds - pos.cost_per_share * pos.shares,
            pnl_pct=pnl_pct,
            reason=reason,
        ))
        del self.positions[code]

    def run(self) -> "MomentumBacktest":
        from strategy import get_rebalance_dates, rank_momentum

        all_dates       = sorted(set(
            d for df in self.stock_data.values() for d in df["date"]
        ))
        rebalance_dates = set(get_rebalance_dates(all_dates, self.rebalance_freq))

        for today in all_dates:
            day_prices = {}
            day_rows   = {}
            for code, df in self.stock_data.items():
                row = df[df["date"] == today]
                if not row.empty:
                    r = row.iloc[0]
                    day_prices[code] = r["close"]
                    day_rows[code]   = r

            # ── 止损检查（每日）─────────────────────────────
            to_close = []
            for code, pos in self.positions.items():
                if code not in day_prices:
                    continue
                price   = day_prices[code]
                pnl_pct = (price - pos.cost_per_share) / pos.cost_per_share
                pos.highest_price = max(pos.highest_price, price)
                if pnl_pct <= -self.stop_loss_pct:
                    to_close.append((code, price, "止损"))
            for code, price, reason in to_close:
                self._close_position(code, price, today, reason)

            # ── 月度调仓 ─────────────────────────────────────
            if today in rebalance_dates:
                ranked = rank_momentum(self.stock_data, today, self.lookback)
                target = set(ranked[:self.top_n])

                # 卖出不在目标池的持仓
                to_sell = [c for c in list(self.positions) if c not in target]
                for code in to_sell:
                    price = day_prices.get(code, self.positions[code].cost_per_share)
                    self._close_position(code, price, today, "调仓换股")

                # 买入目标池中尚未持有的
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
                        code=code,
                        entry_date=today,
                        entry_price=price,
                        shares=shares,
                        cost_per_share=price,
                        highest_price=price,
                    )

            # ── 记录净值 ──────────────────────────────────────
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
        years      = total_days / 365.0
        final_val  = equity.iloc[-1]
        annualized = (final_val / self.initial_capital) ** (1 / years) - 1 if years > 0 else 0

        rolling_max = equity.cummax()
        max_dd      = ((equity - rolling_max) / rolling_max).min()

        daily_ret = equity.pct_change().dropna()
        sharpe    = (daily_ret.mean() * 252 - 0.03) / (daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0

        return {
            "策略":         "动量轮动",
            "调仓周期":      f"每{self.rebalance_freq}交易日",
            "动量回看":      f"{self.lookback}日",
            "持仓数量":      f"Top {self.top_n}",
            "止损线":        f"{self.stop_loss_pct*100:.0f}%",
            "总交易次数":    len(trades),
            "胜率":         f"{len(wins)/len(trades)*100:.1f}%",
            "平均盈利":      f"¥{np.mean(wins):.0f}" if wins else "N/A",
            "平均亏损":      f"¥{abs(np.mean(losses)):.0f}" if losses else "N/A",
            "盈亏比":       f"{abs(np.mean(wins)/np.mean(losses)):.2f}" if wins and losses else "N/A",
            "总盈亏":        f"¥{sum(pnls):.0f}",
            "最大回撤":      f"{max_dd*100:.1f}%",
            "年化收益率":    f"{annualized*100:.1f}%",
            "夏普比率":      f"{sharpe:.2f}",
            "初始资金":      f"¥{self.initial_capital:,.0f}",
            "最终资金":      f"¥{final_val:,.0f}",
        }

    def trade_log(self) -> pd.DataFrame:
        return pd.DataFrame([vars(t) for t in self.trades if t.exit_date])

    def equity_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_curve)

# ══════════════════════════════════════════════════════════════
#  双动量策略回测引擎
#  在动量策略基础上加「市场过滤器」：
#  - 沪深300过去22日收益率 > 0 → 正常买入Top N
#  - 沪深300过去22日收益率 ≤ 0 → 清仓空仓，等市场转正再入场
# ══════════════════════════════════════════════════════════════

class DualMomentumBacktest(MomentumBacktest):
    def __init__(self, stock_data, benchmark_df: pd.DataFrame, **kwargs):
        super().__init__(stock_data, **kwargs)
        bm = benchmark_df.copy()
        bm["date"] = pd.to_datetime(bm["date"])
        self.benchmark = bm.set_index("date")["close"]
        self.market_filter_log: List[dict] = []

    def _market_is_bull(self, date) -> bool:
        """沪深300过去22个交易日涨跌幅 > 0 则认为市场偏多"""
        past = self.benchmark[self.benchmark.index <= date].tail(23)
        if len(past) < 2:
            return True
        ret = (past.iloc[-1] - past.iloc[0]) / past.iloc[0]
        return ret > 0

    def run(self) -> "DualMomentumBacktest":
        from strategy import get_rebalance_dates, rank_momentum

        all_dates       = sorted(set(
            d for df in self.stock_data.values() for d in df["date"]
        ))
        rebalance_dates = set(get_rebalance_dates(all_dates, self.rebalance_freq))
        in_market       = True

        for today in all_dates:
            day_prices = {}
            for code, df in self.stock_data.items():
                row = df[df["date"] == today]
                if not row.empty:
                    day_prices[code] = row.iloc[0]["close"]

            # 止损（每日）
            if in_market:
                to_close = []
                for code, pos in self.positions.items():
                    if code not in day_prices:
                        continue
                    price   = day_prices[code]
                    pnl_pct = (price - pos.cost_per_share) / pos.cost_per_share
                    pos.highest_price = max(pos.highest_price, price)
                    if pnl_pct <= -self.stop_loss_pct:
                        to_close.append((code, price, "止损"))
                for code, price, reason in to_close:
                    self._close_position(code, price, today, reason)

            # 月度调仓
            if today in rebalance_dates:
                bull = self._market_is_bull(today)
                self.market_filter_log.append({
                    "date": today, "is_bull": bull, "positions": len(self.positions),
                })

                if not bull:
                    # 熊市：清仓空仓
                    if self.positions:
                        print(f"   [{today.date()}] 沪深300偏空 → 清仓空仓")
                    for code in list(self.positions):
                        price = day_prices.get(code, self.positions[code].cost_per_share)
                        self._close_position(code, price, today, "熊市空仓")
                    in_market = False
                else:
                    # 牛市：正常动量轮动
                    in_market = True
                    ranked = rank_momentum(self.stock_data, today, self.lookback)
                    target = set(ranked[:self.top_n])

                    for code in list(self.positions):
                        if code not in target:
                            price = day_prices.get(code, self.positions[code].cost_per_share)
                            self._close_position(code, price, today, "调仓换股")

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

            # 记录净值
            val = self.capital + sum(
                day_prices.get(c, p.cost_per_share) * p.shares
                for c, p in self.positions.items()
            )
            self.equity_curve.append({
                "date": today, "value": val, "cash": self.capital,
                "positions": len(self.positions), "in_market": in_market,
            })

        return self

    def stats(self) -> dict:
        s = super().stats()
        s["策略"] = "双动量（市场过滤）"
        eq = pd.DataFrame(self.equity_curve)
        cash_days  = (eq["positions"] == 0).sum()
        bear_count = sum(1 for r in self.market_filter_log if not r["is_bull"])
        s["空仓天数占比"]  = f"{cash_days/len(eq)*100:.1f}%"
        s["熊市过滤触发"]  = f"{bear_count} 次"
        return s


# ══════════════════════════════════════════════════════════════
#  多因子选股回测引擎
#  每月用综合因子分排名，买入前 top_pct 的股票
#  可叠加市场过滤器（双动量思路）
# ══════════════════════════════════════════════════════════════

class MultiFactorBacktest:
    def __init__(
        self,
        stock_data: Dict[str, pd.DataFrame],
        initial_capital: float = INITIAL_CAPITAL,
        top_n: int = 5,
        rebalance_freq: int = 22,
        stop_loss_pct: float = 0.10,
        weights: dict = None,
        benchmark_df: pd.DataFrame = None,   # 非None时启用市场过滤
    ):
        self.stock_data      = stock_data
        self.capital         = initial_capital
        self.initial_capital = initial_capital
        self.top_n           = top_n
        self.rebalance_freq  = rebalance_freq
        self.stop_loss_pct   = stop_loss_pct
        self.weights         = weights
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade]             = []
        self.equity_curve: List[dict]        = []
        self.factor_log: List[dict]          = []  # 每次调仓的因子快照

        # 市场过滤器（可选）
        self.use_filter = benchmark_df is not None
        if self.use_filter:
            bm = benchmark_df.copy()
            bm["date"] = pd.to_datetime(bm["date"])
            self.benchmark = bm.set_index("date")["close"]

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

    def _market_is_bull(self, date) -> bool:
        past = self.benchmark[self.benchmark.index <= date].tail(23)
        if len(past) < 2:
            return True
        return (past.iloc[-1] - past.iloc[0]) / past.iloc[0] > 0

    def run(self) -> "MultiFactorBacktest":
        from multi_factor import score_universe
        from strategy import get_rebalance_dates

        all_dates       = sorted(set(
            d for df in self.stock_data.values() for d in df["date"]
        ))
        rebalance_dates = set(get_rebalance_dates(all_dates, self.rebalance_freq))
        in_market       = True

        for today in all_dates:
            day_prices = {
                code: df[df["date"] == today].iloc[0]["close"]
                for code, df in self.stock_data.items()
                if not df[df["date"] == today].empty
            }

            # ── 止损（每日）────────────────────────────────────
            for code in list(self.positions):
                if code not in day_prices:
                    continue
                price   = day_prices[code]
                pos     = self.positions[code]
                pnl_pct = (price - pos.cost_per_share) / pos.cost_per_share
                pos.highest_price = max(pos.highest_price, price)
                if pnl_pct <= -self.stop_loss_pct:
                    self._close_position(code, price, today, "止损")

            # ── 月度调仓 ─────────────────────────────────────────
            if today in rebalance_dates:
                # 市场过滤
                if self.use_filter and not self._market_is_bull(today):
                    if self.positions:
                        print(f"   [{today.date()}] 市场偏空 → 空仓")
                    for code in list(self.positions):
                        self._close_position(
                            code, day_prices.get(code, self.positions[code].cost_per_share),
                            today, "熊市空仓"
                        )
                    in_market = False
                else:
                    in_market = True
                    # 打因子分、选股
                    scored = score_universe(self.stock_data, today, self.weights)
                    if scored.empty:
                        continue
                    target = set(scored.head(self.top_n)["code"].tolist())

                    # 记录本次调仓的因子快照
                    snap = scored.head(self.top_n).copy()
                    snap["rebalance_date"] = today
                    self.factor_log.append(snap)

                    # 卖出跌出目标池的持仓
                    for code in list(self.positions):
                        if code not in target:
                            price = day_prices.get(code, self.positions[code].cost_per_share)
                            self._close_position(code, price, today, "因子调仓")

                    # 买入新入选的股票
                    budget_each = self.initial_capital / self.top_n
                    for code in scored.head(self.top_n)["code"]:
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

            # ── 净值 ─────────────────────────────────────────────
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
        years      = total_days / 365.0
        final_val  = equity.iloc[-1]
        annualized = (final_val / self.initial_capital) ** (1 / years) - 1 if years > 0 else 0

        rolling_max = equity.cummax()
        max_dd      = ((equity - rolling_max) / rolling_max).min()

        daily_ret = equity.pct_change().dropna()
        sharpe    = (daily_ret.mean() * 252 - 0.03) / (daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0

        s = {
            "策略":      "多因子选股" + ("（含市场过滤）" if self.use_filter else ""),
            "因子权重":  str(self.weights or "动量30%/质量25%/价值25%/低波20%"),
            "调仓周期":  f"每{self.rebalance_freq}交易日",
            "持仓数量":  f"Top {self.top_n}",
            "止损线":    f"{self.stop_loss_pct*100:.0f}%",
            "总交易次数": len(trades),
            "胜率":      f"{len(wins)/len(trades)*100:.1f}%",
            "平均盈利":  f"¥{np.mean(wins):.0f}" if wins else "N/A",
            "平均亏损":  f"¥{abs(np.mean(losses)):.0f}" if losses else "N/A",
            "盈亏比":    f"{abs(np.mean(wins)/np.mean(losses)):.2f}" if wins and losses else "N/A",
            "总盈亏":    f"¥{sum(pnls):.0f}",
            "最大回撤":  f"{max_dd*100:.1f}%",
            "年化收益率": f"{annualized*100:.1f}%",
            "夏普比率":  f"{sharpe:.2f}",
            "初始资金":  f"¥{self.initial_capital:,.0f}",
            "最终资金":  f"¥{final_val:,.0f}",
        }

        if self.use_filter:
            eq_df      = pd.DataFrame(self.equity_curve)
            cash_days  = (eq_df["positions"] == 0).sum()
            s["空仓天数占比"] = f"{cash_days/len(eq_df)*100:.1f}%"

        return s

    def trade_log(self) -> pd.DataFrame:
        return pd.DataFrame([vars(t) for t in self.trades if t.exit_date])

    def equity_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_curve)

    def factor_snapshot(self) -> pd.DataFrame:
        """所有调仓日的因子得分快照，用于分析哪些因子贡献最大"""
        if not self.factor_log:
            return pd.DataFrame()
        return pd.concat(self.factor_log, ignore_index=True)
