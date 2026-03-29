"""
报告生成：净值曲线图 + Excel 交易日志
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 中文字体
plt.rcParams["font.sans-serif"] = ["PingFang SC", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def plot_equity(equity_df: pd.DataFrame, stats: dict, benchmark_df: pd.DataFrame = None):
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1]})

    eq = equity_df.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.set_index("date")

    # 净值（归一化）
    ax1 = axes[0]
    nav = eq["value"] / eq["value"].iloc[0]
    ax1.plot(nav.index, nav.values, color="#E84B3A", linewidth=1.8, label="策略净值")

    if benchmark_df is not None and not benchmark_df.empty:
        bm = benchmark_df.copy()
        bm["date"] = pd.to_datetime(bm["date"])
        bm = bm.set_index("date").reindex(nav.index, method="ffill")
        bm_nav = bm["close"] / bm["close"].iloc[0]
        ax1.plot(bm_nav.index, bm_nav.values, color="#3A7DDA", linewidth=1.2,
                 linestyle="--", label="沪深300基准")

    ax1.axhline(1.0, color="gray", linestyle=":", linewidth=0.8)
    ax1.set_title("策略回测净值曲线", fontsize=14, fontweight="bold")
    ax1.set_ylabel("净值")
    ax1.legend(loc="upper left")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # 回撤
    ax2 = axes[1]
    rolling_max = nav.cummax()
    drawdown    = (nav - rolling_max) / rolling_max * 100
    ax2.fill_between(drawdown.index, drawdown.values, 0, color="#E84B3A", alpha=0.4)
    ax2.set_ylabel("回撤 %")
    ax2.set_title("回撤曲线")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "equity_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f">> 净值曲线已保存：{path}")


def save_excel(trade_log: pd.DataFrame, stats: dict, equity_df: pd.DataFrame):
    path = os.path.join(OUTPUT_DIR, "backtest_report.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        # 绩效摘要
        summary = pd.DataFrame(list(stats.items()), columns=["指标", "值"])
        summary.to_excel(writer, sheet_name="绩效摘要", index=False)

        # 交易明细
        if not trade_log.empty:
            trade_log.to_excel(writer, sheet_name="交易明细", index=False)

        # 净值曲线
        equity_df.to_excel(writer, sheet_name="净值数据", index=False)

    print(f">> Excel 报告已保存：{path}")


def print_stats(stats: dict):
    print("\n" + "="*45)
    print("          回测绩效报告")
    print("="*45)
    for k, v in stats.items():
        print(f"  {k:<14} {v}")
    print("="*45 + "\n")
