"""
可转债轮动策略回测入口

用法：
    python run_bond.py                  # 默认 2022-2026，无市场过滤
    python run_bond.py --filter         # 启用沪深300市场过滤
    python run_bond.py --start 20210101 # 自定义起始日期
"""
import argparse
import pandas as pd

from bond_data import get_bond_list, batch_get_bonds
from bond_backtest import ConvertibleBondBacktest
from data_fetcher import get_benchmark
from report import plot_equity, save_excel, print_stats

INITIAL_CAPITAL = 100_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start",  default="20220101", help="回测起始日期")
    parser.add_argument("--end",    default="20260321", help="回测结束日期")
    parser.add_argument("--top-n",  type=int, default=10, help="持仓债券数量（默认10）")
    parser.add_argument("--filter", action="store_true",  help="启用沪深300市场过滤")
    args = parser.parse_args()

    print(f"\n{'='*52}")
    print(f"  可转债动量轮动策略回测")
    print(f"  区间：{args.start} → {args.end}")
    print(f"  初始资金：¥{INITIAL_CAPITAL:,}  持仓：Top {args.top_n}")
    print(f"{'='*52}\n")

    # ── Step 1: 筛选可转债池 ──────────────────────────────────
    print(">> Step 1: 获取并筛选可转债列表...")
    bond_list = get_bond_list(
        max_price=130.0,      # 不买高于130元的债（溢价过高）
        max_premium=40.0,     # 转股溢价率 < 40%
        min_rating="AA-",     # 评级门槛
    )
    print(f"   筛选后：{len(bond_list)} 只可转债")
    print(f"   价格区间：{bond_list['债现价'].min():.1f} ~ {bond_list['债现价'].max():.1f} 元")
    print(f"   溢价率区间：{bond_list['转股溢价率'].min():.1f}% ~ {bond_list['转股溢价率'].max():.1f}%")
    if bond_list.empty:
        print("  [!] 无符合条件的可转债")
        return

    codes      = bond_list["债券代码"].tolist()
    bond_names = dict(zip(bond_list["债券代码"], bond_list["债券简称"]))

    # ── Step 2: 获取历史价格 ──────────────────────────────────
    print(f"\n>> Step 2: 拉取 {len(codes)} 只可转债历史数据（首次约需3-5分钟）...")
    bond_data = batch_get_bonds(codes, args.start, args.end)
    print(f"   有效债券：{len(bond_data)} 只")

    if len(bond_data) < args.top_n:
        print(f"  [!] 有效债券不足 {args.top_n} 只，请调整参数")
        return

    # ── Step 3: 回测 ─────────────────────────────────────────
    print(f"\n>> Step 3: 开始回测...")
    benchmark = get_benchmark(args.start, args.end) if args.filter else None

    bt = ConvertibleBondBacktest(
        bond_data      = bond_data,
        bond_names     = bond_names,
        initial_capital= INITIAL_CAPITAL,
        top_n          = args.top_n,
        lookback       = 20,
        rebalance_freq = 22,
        stop_loss_pct  = 0.10,
        exit_price     = 150.0,
        benchmark_df   = benchmark,
    )
    bt.run()

    # ── Step 4: 报告 ─────────────────────────────────────────
    stats     = bt.stats()
    trade_log = bt.trade_log()
    equity_df = bt.equity_df()
    benchmark_df = get_benchmark(args.start, args.end)

    print_stats(stats)
    plot_equity(equity_df, stats, benchmark_df)
    save_excel(trade_log, stats, equity_df)

    # 最近10笔交易
    if not trade_log.empty:
        print("\n>> 最近 10 笔交易：")
        cols = ["code", "name", "entry_date", "entry_price",
                "exit_date", "exit_price", "pnl_pct", "reason"]
        avail = [c for c in cols if c in trade_log.columns]
        print(trade_log[avail].tail(10).to_string(index=False))

        # 统计各出场原因
        print("\n>> 出场原因分布：")
        print(trade_log["reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
