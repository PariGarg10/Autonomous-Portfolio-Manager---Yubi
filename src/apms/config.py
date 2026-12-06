"""Run configuration. Every field can be overridden from the CLI."""

from __future__ import annotations

from dataclasses import asdict, dataclass

MAX_WITHDRAWAL_FRACTION = 0.95  # a single withdrawal is capped at 95% of NAV


@dataclass(frozen=True)
class SimConfig:
    seed: int = 42
    n_clients: int = 50
    n_days: int = 504  # two years of trading days
    burn_in_days: int = 252  # price history visible to agents before day 0
    rebalance_interval: int = 21  # scheduled review cadence (staggered across clients)
    drift_threshold: float = 0.05  # max |w - target| before an unscheduled rebalance
    risk_free_rate: float = 0.035
    compliance_buffer: float = 0.02  # targets sit this far inside every weight limit
    cash_buffer: float = 0.005
    turnover_penalty: float = 2.0
    escalation_sla_days: int = 5  # simulated human review desk amends an infeasible mandate after this
    desk_threads: int = 4  # client desks run concurrently within each day (1 = sequential)
    # Execution realism (see transition.py). Off = frictionless: fee only, unlimited size, instant cash.
    realistic_execution: bool = True
    participation_cap: float = 0.10  # firm may trade at most this fraction of an instrument's ADV per day
    impact_y: float = 0.5  # square-root impact constant: cost = Y * sigma_daily * sqrt(notional / ADV)
    aum_scale: float = 1.0  # multiplies every client's capital (capacity study)
    firm_capital: float = 0.0  # total committed capital of the whole firm (set by the runner; 0 = this book)
    scenario: str = "adversarial"
    # Ablation switches (all on = the full system). Used by `python -m apms.ablation`.
    use_signal: bool = True  # ResearchAgent momentum signal (off = prior-only expected returns)
    use_risk_agent: bool = True  # RiskAgent regime / drawdown cuts (off = fixed vol target)
    use_vol_target: bool = True  # vol constraint in the optimiser (off = mean-variance on gamma only)

    def to_dict(self) -> dict:
        return asdict(self)
