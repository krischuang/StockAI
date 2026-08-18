"""
Portfolio Risk, Capital Allocation & Ledger (Phase 5.0).

Answers the question Phase 4.9 (profitability validation) leaves open: given
N strategies that each individually have realistic after-cost edge, how much
paper capital should each receive, how is portfolio-level risk controlled
across all of them at once, and can the platform compute true portfolio PnL
from an auditable ledger rather than periodic broker-snapshot approximation?

This package is intentionally separate from quant_platform/portfolio/
(CapitalAllocator/PortfolioConstructor), which are offline research tools
operating on historical returns and are not wired into the autonomous
pipeline. Everything here is runtime, paper-trading-only, and feeds the
`portfolio_allocation_and_risk_check` pipeline stage
(quant_platform/autonomous/orchestrator.py).

No module in this package ever imports or constructs IBKRLiveBrokerAdapter.
"""
