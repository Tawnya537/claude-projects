"""
主入口：运行完整回测流程

用法：
    python run.py --quick                        # 趋势策略（默认）
    python run.py --quick --strategy momentum    # 动量轮动策略
"""
import sys
import argparse
import pandas as pd

from config import BACKTEST_START, BACKTEST_END, INITIAL_CAPITAL
from data_fetcher import batch_get_daily, batch_get_etf, get_benchmark, batch_get_fundamentals
from strategy import filter_fundamentals, generate_signals
from backtest import Backtest, MomentumBacktest, DualMomentumBacktest, MultiFactorBacktest
from report import plot_equity, save_excel, print_stats


# ── 快速测试用的股票池（白马股，跳过基本面拉取）─────────────────
QUICK_POOL = [
    "600519",  # 贵州茅台
    "000858",  # 五粮液
    "601318",  # 中国平安
    "000333",  # 美的集团
    "002415",  # 海康威视
    "600036",  # 招商银行
    "000568",  # 泸州老窖
    "601888",  # 中国中免
    "002594",  # 比亚迪
    "300750",  # 宁德时代
    "600900",  # 长江电力
    "601899",  # 紫金矿业
]

# ── AI科技主题股票池 ───────────────────────────────────────────
THEME_POOL = {
    # AI / 算力硬件
    "688041": "海光信息",    # CPU/GPU 国产算力
    "688256": "寒武纪",      # AI芯片
    "688008": "澜起科技",    # 内存接口芯片
    "000977": "浪潮信息",    # AI服务器
    "603019": "中科曙光",    # 服务器
    "002837": "英维克",      # 液冷散热
    "688126": "沪硅产业",    # 硅片

    # 电力 / 数据中心用电
    "600875": "东方电气",    # 电力设备
    "000401": "特变电工",    # 变压器
    "002028": "思源电气",    # 电力设备
    "000400": "许继电气",    # 继电保护

    # 光通信
    "300308": "中际旭创",    # 光模块龙头
    "300394": "天孚通信",    # 光器件
    "300502": "新易盛",      # 光模块
    "000988": "华工科技",    # 激光+光通信
    "002281": "光迅科技",    # 光模块
    "603083": "剑桥科技",    # 光通信

    # 先进封装
    "600584": "长电科技",    # 封装龙头
    "002156": "通富微电",    # 先进封装
    "002185": "华天科技",    # 封装
    "603005": "晶方科技",    # 晶圆级封装

    # 半导体设备
    "002371": "北方华创",    # 设备龙头
    "688012": "中微公司",    # 刻蚀设备
    "688120": "华海清科",    # CMP设备
    "688082": "盛美上海",    # 清洗设备
    "688037": "芯源微",      # 涂胶显影
    "688072": "拓荆科技",    # CVD设备
    "603690": "至纯科技",    # 半导体洁净
    "300567": "精测电子",    # 测试设备
}


# ── 扩展AI科技主题池 ────────────────────────────────────────────
EXPANDED_THEME_POOL = {
    # AI / 算力 / 芯片设计
    "688041": "海光信息",    # CPU/GPU
    "688256": "寒武纪",      # AI芯片
    "688008": "澜起科技",    # 内存接口芯片
    "688047": "龙芯中科",    # 国产CPU
    "688521": "芯原股份",    # 芯片IP
    "688981": "中芯国际",    # 晶圆代工
    "688396": "华润微",      # 功率半导体
    "002049": "紫光国微",    # FPGA/安全芯片
    "300496": "中科创达",    # 嵌入式OS/AI
    "603160": "汇顶科技",    # MCU/触控芯片
    "300782": "卓胜微",      # 射频芯片
    "688536": "思瑞浦",      # 模拟芯片
    "688018": "乐鑫科技",    # IoT芯片
    # 服务器 / 算力基础设施
    "000977": "浪潮信息",    # AI服务器
    "603019": "中科曙光",    # 服务器
    "002837": "英维克",      # 液冷散热
    "688126": "沪硅产业",    # 硅片
    "002938": "鹏鼎控股",    # PCB
    "002241": "歌尔股份",    # 精密制造
    # 光通信
    "300308": "中际旭创",    # 光模块龙头
    "300394": "天孚通信",    # 光器件
    "300502": "新易盛",      # 光模块
    "002281": "光迅科技",    # 光模块
    "603083": "剑桥科技",    # 光通信
    "000988": "华工科技",    # 激光+光通信
    "300570": "太辰光",      # 光器件
    "600487": "亨通光电",    # 光纤光缆
    "600522": "中天科技",    # 光纤
    "002475": "立讯精密",    # 连接器/光模块
    "000063": "中兴通讯",    # 光通信设备
    # 先进封装
    "600584": "长电科技",    # 封装龙头
    "002156": "通富微电",    # 先进封装
    "002185": "华天科技",    # 封装
    "603005": "晶方科技",    # 晶圆级封装
    "688216": "气派科技",    # 封装
    "688019": "安集科技",    # CMP抛光液
    "688325": "利扬芯片",    # 芯片测试
    # 半导体设备
    "002371": "北方华创",    # 设备龙头
    "688012": "中微公司",    # 刻蚀设备
    "688120": "华海清科",    # CMP设备
    "688082": "盛美上海",    # 清洗设备
    "688037": "芯源微",      # 涂胶显影
    "688072": "拓荆科技",    # CVD设备
    "603690": "至纯科技",    # 半导体洁净
    "300567": "精测电子",    # 测试设备
    "300604": "长川科技",    # 测试设备
    "688025": "杰普特",      # 激光设备
    # 电力 / 数据中心用电
    "600875": "东方电气",    # 电力设备
    "000401": "特变电工",    # 变压器
    "002028": "思源电气",    # 电力设备
    "000400": "许继电气",    # 继电保护
    "601727": "上海电气",    # 综合电气
    "600550": "天威保变",    # 变压器
    "300274": "阳光电源",    # 逆变器/储能
}

# ── 行业ETF池 ──────────────────────────────────────────────────
ETF_POOL = {
    # 科技 / AI / 半导体
    "512480": "半导体ETF",
    "159995": "芯片ETF",
    "515000": "科技ETF",
    "515880": "通信ETF",
    "159819": "人工智能ETF",
    "562500": "机器人ETF",
    # 新能源 / 电力
    "516160": "新能源ETF",
    "515790": "光伏ETF",
    "561560": "电力ETF",
    # 军工 / 有色 / 资源
    "512660": "军工ETF",
    "512400": "有色金属ETF",
    "159628": "稀土ETF",
    # 消费 / 医药
    "159928": "消费ETF",
    "515170": "食品饮料ETF",
    "512010": "医药ETF",
    # 金融 / 地产
    "512800": "银行ETF",
    "512200": "房地产ETF",
    # 宽基（用于对比）
    "510300": "沪深300ETF",
    "510500": "中证500ETF",
}


def fetch_benchmark() -> pd.DataFrame:
    return get_benchmark(BACKTEST_START, BACKTEST_END)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="使用预设白马股池")
    parser.add_argument("--theme", action="store_true", help="使用AI科技主题股票池（29只）")
    parser.add_argument("--expanded", action="store_true", help="使用扩展AI科技主题池（55只）")
    parser.add_argument("--etf", action="store_true", help="使用行业ETF池")
    parser.add_argument("--max-stocks", type=int, default=30, help="基本面筛选后取前N只（默认30）")
    parser.add_argument("--strategy", choices=["trend", "momentum", "dual", "multifactor"], default="momentum", help="策略选择")
    args = parser.parse_args()

    strategy_name = {
        "trend": "趋势跟踪",
        "momentum": "动量轮动",
        "dual": "双动量（市场过滤）",
        "multifactor": "多因子选股",
    }.get(args.strategy)
    print(f"\n{'='*50}")
    print(f"  A股选股策略回测  [{strategy_name}]")
    print(f"  区间：{BACKTEST_START} → {BACKTEST_END}")
    print(f"  初始资金：¥{INITIAL_CAPITAL:,}")
    print(f"{'='*50}\n")

    # ── Step 1: 确定股票池 ────────────────────────────────────
    if args.expanded:
        codes = list(EXPANDED_THEME_POOL.keys())
        labels = EXPANDED_THEME_POOL
        print(f">> 扩展AI科技主题池：{len(codes)} 只\n")
        for code, name in EXPANDED_THEME_POOL.items():
            print(f"   {code}  {name}")
        print()
    elif args.etf:
        codes = list(ETF_POOL.keys())
        labels = ETF_POOL
        print(f">> 行业ETF池：{len(codes)} 只\n")
        for code, name in ETF_POOL.items():
            print(f"   {code}  {name}")
        print()
    elif args.theme:
        codes = list(THEME_POOL.keys())
        labels = THEME_POOL
        print(f">> AI科技主题股票池：{len(codes)} 只\n")
        for code, name in THEME_POOL.items():
            print(f"   {code}  {name}")
        print()
    elif args.quick:
        codes = QUICK_POOL
        labels = {c: c for c in codes}
        print(f">> 快速模式：使用预设 {len(codes)} 只股票\n")
    else:
        import akshare as ak
        print(">> Step 1: 获取 A 股列表...")
        stock_list = ak.stock_info_a_code_name()
        stock_list.columns = ["code", "name"]
        all_codes  = stock_list["code"].tolist()
        print(f"   共 {len(all_codes)} 只股票")

        print("\n>> Step 2: 批量获取基本面数据（首次较慢，约 30-60 分钟）...")
        fund_df = batch_get_fundamentals(all_codes[:500])

        print("\n>> Step 3: 基本面过滤...")
        passed = filter_fundamentals(fund_df)
        print(f"   通过筛选：{len(passed)} 只")

        if passed.empty:
            print("  [!] 没有股票通过基本面过滤，请调整参数")
            return

        codes  = passed.head(args.max_stocks)["code"].tolist()
        labels = {c: c for c in codes}
        print(f"   取前 {len(codes)} 只进入回测")

    # ── Step 2: 拉取日线 ─────────────────────────────────────
    print(f"\n>> 获取日线数据...")
    if args.etf:
        raw_data = batch_get_etf(codes, BACKTEST_START, BACKTEST_END)
    else:
        raw_data = batch_get_daily(codes, BACKTEST_START, BACKTEST_END)
    stock_data = {}
    for code, df in raw_data.items():
        if len(df) < 60:
            continue
        # 趋势策略需要信号列；动量策略只需原始价格
        stock_data[code] = generate_signals(df) if args.strategy == "trend" else df

    print(f"   有效股票：{len(stock_data)} 只")

    if not stock_data:
        print("  [!] 无有效数据，退出")
        return

    # ── Step 3: 回测 ──────────────────────────────────────────
    print(f"\n>> 开始回测 [{strategy_name}]...")
    if args.strategy == "multifactor":
        benchmark = fetch_benchmark()
        # B方案：只保留动量+质量，去掉价值和低波动
        mf_weights = {"momentum": 0.60, "quality": 0.40, "value": 0.0, "lowvol": 0.0}
        bt = MultiFactorBacktest(
            stock_data, initial_capital=INITIAL_CAPITAL,
            top_n=5, rebalance_freq=22, stop_loss_pct=0.10,
            weights=mf_weights,
            benchmark_df=benchmark,
        )
    elif args.strategy == "dual":
        benchmark = fetch_benchmark()
        bt = DualMomentumBacktest(
            stock_data, benchmark_df=benchmark,
            initial_capital=INITIAL_CAPITAL,
            top_n=5, lookback=20, rebalance_freq=22, stop_loss_pct=0.10,
        )
    elif args.strategy == "momentum":
        bt = MomentumBacktest(
            stock_data, initial_capital=INITIAL_CAPITAL,
            top_n=5, lookback=20, rebalance_freq=22, stop_loss_pct=0.10,
        )
    else:
        bt = Backtest(stock_data, initial_capital=INITIAL_CAPITAL)
    bt.run()

    # ── Step 4: 报告 ──────────────────────────────────────────
    stats      = bt.stats()
    trade_log  = bt.trade_log()
    equity_df  = bt.equity_df()
    benchmark  = fetch_benchmark()

    print_stats(stats)
    plot_equity(equity_df, stats, benchmark)
    save_excel(trade_log, stats, equity_df)

    # 打印最近10笔交易
    if not trade_log.empty:
        print("\n>> 最近 10 笔交易：")
        cols = ["code", "entry_date", "entry_price", "exit_date", "exit_price", "pnl_pct", "reason"]
        print(trade_log[cols].tail(10).to_string(index=False))

    # 多因子策略：额外输出因子贡献分析
    if args.strategy == "multifactor" and hasattr(bt, "factor_snapshot"):
        snap = bt.factor_snapshot()
        if not snap.empty:
            print("\n>> 因子得分统计（入选股票的平均百分位）：")
            for f in ["momentum", "quality", "value", "lowvol"]:
                if f in snap.columns:
                    print(f"   {f:<12} 平均={snap[f].mean():.2f}  最高={snap[f].max():.2f}  最低={snap[f].min():.2f}")
            print(f"\n>> 出现频率最高的前10只股票：")
            top = snap["code"].value_counts().head(10)
            for code, cnt in top.items():
                print(f"   {code}  入选 {cnt} 次")


if __name__ == "__main__":
    main()
