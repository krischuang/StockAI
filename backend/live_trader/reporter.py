"""Generate daily trading reports (console + JSON file)."""

import json
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)
REPORTS_DIR = Path(__file__).parent / "reports"


def generate_report(summary: dict, decisions: list, signals: list, run_time: datetime) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    date_str = run_time.strftime("%Y-%m-%d")

    # Console summary
    print("\n" + "=" * 55)
    print(f"  DAILY TRADING REPORT  —  {date_str}")
    print("=" * 55)
    print(f"  Portfolio Equity   :  ${summary['equity']:>12,.2f}")
    print(f"  Cash               :  ${summary['cash']:>12,.2f}")
    print(f"  Total Return       :  {summary['total_return_pct']:>11.2f}%")
    print(f"  Drawdown           :  {summary['drawdown_pct']:>11.2f}%")
    print(f"  Open Positions     :  {len(summary['open_positions']):>12}")
    print(f"  Total Trades       :  {summary['total_trades']:>12}")
    print("-" * 55)

    if summary["open_positions"]:
        print("  OPEN POSITIONS:")
        for sym, pos in summary["open_positions"].items():
            current = pos.get("current")
            if current and pos["avg_cost"]:
                pnl_pct = (current - pos["avg_cost"]) / pos["avg_cost"] * 100
                print(f"    {sym:<12} {pos['shares']:.4f} shares  "
                      f"cost ${pos['avg_cost']:.2f}  now ${current:.2f}  {pnl_pct:+.1f}%")
            else:
                print(f"    {sym:<12} {pos['shares']:.4f} shares  cost ${pos['avg_cost']:.2f}")

    if decisions:
        print("-" * 55)
        print("  TODAY'S DECISIONS:")
        for d in decisions:
            if d.action != "hold":
                print(f"    [{d.action.upper():<18}] {d.symbol:<12} {d.shares:.4f} shares — {d.reason}")

    if signals:
        print("-" * 55)
        print("  STRATEGY SIGNALS:")
        for s in signals:
            print(f"    [{s.action.upper():<4}] {s.symbol:<12} strength={s.strength:.2f}  {s.reason}")

    print("=" * 55 + "\n")

    # Save JSON report
    report = {
        "date": date_str,
        "run_time": run_time.isoformat(),
        "summary": summary,
        "decisions": [{"symbol": d.symbol, "action": d.action, "shares": d.shares, "reason": d.reason}
                      for d in decisions],
        "signals": [{"symbol": s.symbol, "action": s.action, "strength": s.strength, "reason": s.reason}
                    for s in signals],
    }
    out_file = REPORTS_DIR / f"report_{date_str}.json"
    out_file.write_text(json.dumps(report, indent=2))
    logger.info("Report saved to %s", out_file)
