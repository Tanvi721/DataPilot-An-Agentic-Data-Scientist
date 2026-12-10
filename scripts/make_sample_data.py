"""Generate a realistic, reproducible SaaS-subscription dataset (customers, orders, tickets).

    python -m scripts.make_sample_data            # writes CSVs to data/sample/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import ROOT


def generate(out_dir: Path, n_customers: int = 3000, seed: int = 42) -> list[Path]:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    regions = np.array(["North", "South", "East", "West"])
    plans = np.array(["Basic", "Pro", "Enterprise"])
    channels = np.array(["Organic", "Referral", "Paid Ads", "Partner"])

    customer_id = np.arange(1, n_customers + 1)
    signup = pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, n_customers), unit="D")
    plan = rng.choice(plans, n_customers, p=[0.5, 0.35, 0.15])
    region = rng.choice(regions, n_customers, p=[0.3, 0.25, 0.25, 0.2])
    channel = rng.choice(channels, n_customers, p=[0.35, 0.25, 0.3, 0.1])
    age = np.clip(rng.normal(38, 11, n_customers).round(), 18, 75).astype(int)
    base_price = pd.Series(plan).map({"Basic": 20.0, "Pro": 60.0, "Enterprise": 180.0}).to_numpy()
    monthly_spend = np.round(base_price * rng.uniform(0.8, 1.3, n_customers), 2)
    tenure_months = np.clip(
        ((pd.Timestamp("2025-01-01") - signup).days / 30.4).to_numpy().round(), 1, None
    ).astype(int)
    support_tickets = rng.poisson(1.2 + (plan == "Basic") * 0.8, n_customers)
    logins_per_month = np.clip(rng.normal(14, 6, n_customers) - support_tickets * 0.6, 0, None).round().astype(int)

    logit = (
        -0.4
        + 0.55 * support_tickets
        - 0.09 * logins_per_month
        - 0.015 * tenure_months
        + 0.9 * (plan == "Basic")
        - 0.6 * (plan == "Enterprise")
        + 0.35 * (channel == "Paid Ads")
        + rng.normal(0, 0.6, n_customers)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churned = (rng.uniform(0, 1, n_customers) < churn_prob).astype(int)

    customers = pd.DataFrame(
        {
            "customer_id": customer_id,
            "signup_date": signup.strftime("%Y-%m-%d"),
            "region": region,
            "plan": plan,
            "acquisition_channel": channel,
            "age": age,
            "monthly_spend": monthly_spend,
            "tenure_months": tenure_months,
            "support_tickets": support_tickets,
            "logins_per_month": logins_per_month,
            "churned": churned,
        }
    )

    # orders: several per customer
    n_orders = rng.integers(1, 9, n_customers)
    order_customer = np.repeat(customer_id, n_orders)
    total = len(order_customer)
    cust_signup = np.repeat(signup.to_numpy(), n_orders)
    offset_days = rng.integers(0, 700, total)
    order_date = pd.to_datetime(cust_signup) + pd.to_timedelta(offset_days, unit="D")
    order_date = order_date.where(order_date <= pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-01"))
    categories = rng.choice(["Add-on", "Upgrade", "Training", "Support Pack"], total, p=[0.4, 0.2, 0.25, 0.15])
    amount = np.round(rng.gamma(2.2, 35, total) + pd.Series(categories).map(
        {"Add-on": 10, "Upgrade": 60, "Training": 30, "Support Pack": 20}
    ).to_numpy(), 2)
    discount = np.round(rng.choice([0, 0, 0, 5, 10, 15], total).astype(float), 1)
    orders = pd.DataFrame(
        {
            "order_id": np.arange(1, total + 1),
            "customer_id": order_customer,
            "order_date": order_date.strftime("%Y-%m-%d"),
            "product_category": categories,
            "amount": amount,
            "discount_pct": discount,
        }
    )

    # tickets
    t_counts = support_tickets
    t_customer = np.repeat(customer_id, t_counts)
    n_t = len(t_customer)
    tickets = pd.DataFrame(
        {
            "ticket_id": np.arange(1, n_t + 1),
            "customer_id": t_customer,
            "category": rng.choice(["Billing", "Bug", "How-to", "Outage"], n_t, p=[0.3, 0.3, 0.3, 0.1]),
            "resolution_hours": np.round(rng.gamma(2.0, 9.0, n_t), 1),
            "satisfaction_score": rng.integers(1, 6, n_t),
        }
    )

    paths = []
    for name, df in (("customers", customers), ("orders", orders), ("support_tickets", tickets)):
        p = out_dir / f"{name}.csv"
        df.to_csv(p, index=False)
        paths.append(p)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "data" / "sample"))
    parser.add_argument("--customers", type=int, default=3000)
    args = parser.parse_args()
    paths = generate(Path(args.out), n_customers=args.customers)
    print("Wrote:\n  " + "\n  ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
