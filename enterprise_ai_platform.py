"""Integrated AI-powered sustainable enterprise platform prototype.

This educational prototype uses synthetic data only. It demonstrates the five
report modules: data processing, BFS/DFS search, analytics and charts, energy
forecasting with rule-based emissions monitoring, and a grounded Q&A helper.

Install dependencies with: pip install -r requirements.txt
Run with: python enterprise_ai_platform.py
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error


OUTPUT_DIR = Path(__file__).resolve().parent / "enterprise_ai_output"
RANDOM_SEED = 7
EMISSION_FACTOR_KG_PER_KWH = 0.82  # Illustrative assumption; replace for real use.
MONTHLY_CO2_TARGET_TONNES = 33.0  # Illustrative assumption; replace for real use.


def create_sample_data() -> pd.DataFrame:
    """Create a reproducible 24-month synthetic dataset for the demo."""
    rng = np.random.default_rng(RANDOM_SEED)
    month = np.arange(1, 25)
    date = pd.date_range("2024-01-01", periods=24, freq="MS")

    revenue = 120 + 2.1 * month + 8 * np.sin(month * 2 * np.pi / 12) + rng.normal(0, 3, 24)
    expenses = 91 + 1.4 * month + 5 * np.sin((month + 2) * 2 * np.pi / 12) + rng.normal(0, 2.5, 24)
    profit = revenue - expenses
    complaints = np.clip(69 - 1.0 * month + rng.normal(0, 3, 24), 15, None)
    on_time_deliveries = np.clip(80 + 0.32 * month + rng.normal(0, 1.3, 24), 70, 99)
    energy_kwh = 48_000 + 330 * month + 1_600 * np.sin(month * 2 * np.pi / 12) + rng.normal(0, 500, 24)
    renewable_share_pct = np.linspace(16.8, 39.0, 24) + rng.normal(0, 0.6, 24)
    renewable_share_pct = np.clip(renewable_share_pct, 0, 100)

    return pd.DataFrame({
        "month": month,
        "date": date,
        "revenue_lakh": revenue.round(2),
        "expenses_lakh": expenses.round(2),
        "profit_lakh": profit.round(2),
        "complaints": complaints.round().astype(int),
        "on_time_delivery_pct": on_time_deliveries.round(2),
        "energy_kwh": energy_kwh.round(0).astype(int),
        "renewable_share_pct": renewable_share_pct.round(2),
    })


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, clean, and derive fields used by later modules."""
    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    numeric_columns = [c for c in cleaned.columns if c not in ("date",)]
    cleaned[numeric_columns] = cleaned[numeric_columns].apply(pd.to_numeric, errors="coerce")
    cleaned = cleaned.dropna(subset=["date", "month", "energy_kwh"])
    cleaned = cleaned.drop_duplicates(subset=["month"]).sort_values("month").reset_index(drop=True)
    cleaned["estimated_co2_tonnes"] = (
        cleaned["energy_kwh"]
        * (1 - cleaned["renewable_share_pct"] / 100)
        * EMISSION_FACTOR_KG_PER_KWH
        / 1000
    ).round(2)
    cleaned["co2_status"] = np.where(
        cleaned["estimated_co2_tonnes"] > MONTHLY_CO2_TARGET_TONNES, "ALERT", "OK"
    )
    return cleaned


def make_knowledge_base(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Make a small graph of platform information for BFS/DFS retrieval."""
    latest = df.iloc[-1]
    return {
        "platform": {"text": "The platform combines business data processing, search, analytics, forecasting, and sustainability monitoring.", "links": ["data", "analytics", "sustainability"]},
        "data": {"text": f"The demonstration uses synthetic data for {len(df)} months. It includes revenue, expenses, profit, complaints, delivery performance, energy use, and renewable share.", "links": ["finance", "service", "energy"]},
        "finance": {"text": f"Latest sample revenue is Rs. {latest['revenue_lakh']:.2f} lakh and latest sample profit is Rs. {latest['profit_lakh']:.2f} lakh.", "links": ["analytics"]},
        "service": {"text": f"Latest sample complaints: {int(latest['complaints'])}. Latest on-time delivery: {latest['on_time_delivery_pct']:.1f}%.", "links": ["analytics"]},
        "energy": {"text": f"Latest sample energy use is {int(latest['energy_kwh']):,} kWh, with renewable share {latest['renewable_share_pct']:.1f}%.", "links": ["sustainability", "forecast"]},
        "analytics": {"text": "Analytics calculates summary statistics, yearly comparisons, correlations, and charts from the sample data.", "links": ["forecast"]},
        "forecast": {"text": "The prototype uses linear regression to forecast energy use. A time-based holdout should be used to evaluate forecast error.", "links": ["sustainability"]},
        "sustainability": {"text": f"Emissions are estimated with an illustrative factor of {EMISSION_FACTOR_KG_PER_KWH} kg CO2/kWh, adjusted by renewable share. The illustrative monthly target is {MONTHLY_CO2_TARGET_TONNES} tonnes.", "links": []},
    }


def graph_search(graph: dict[str, dict[str, Any]], start: str, query: str, method: str = "bfs") -> list[str]:
    """Search graph nodes by matching query terms in their text and node name."""
    if start not in graph:
        return []
    stop_words = {"a", "an", "and", "are", "do", "for", "how", "i", "in", "is", "it", "me", "of", "on", "please", "the", "this", "to", "what", "which", "with"}
    query_terms = {term.strip(".,?!:;()") for term in query.lower().split()} - stop_words
    queue = deque([start])
    stack = [start]
    visited: set[str] = set()
    found: list[str] = []

    while (queue if method.lower() == "bfs" else stack):
        node = queue.popleft() if method.lower() == "bfs" else stack.pop()
        if node in visited:
            continue
        visited.add(node)
        searchable = f"{node} {graph[node]['text']}".lower()
        if any(term in searchable for term in query_terms):
            found.append(node)
        neighbors = graph[node]["links"]
        if method.lower() == "bfs":
            queue.extend(n for n in neighbors if n not in visited)
        else:
            stack.extend(n for n in reversed(neighbors) if n not in visited)
    return found


def run_search_demo(graph: dict[str, dict[str, Any]]) -> None:
    query = "energy renewable emissions"
    for method in ("bfs", "dfs"):
        nodes = graph_search(graph, "platform", query, method)
        print(f"{method.upper()} matches for '{query}': {nodes}")
        for node in nodes:
            print(f"  - {graph[node]['text']}")


def run_analytics(df: pd.DataFrame) -> None:
    """Print descriptive statistics and save three charts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    indicators = ["revenue_lakh", "profit_lakh", "complaints", "on_time_delivery_pct"]
    print("\nDescriptive statistics:")
    print(df[indicators].agg(["mean", "min", "max"]).round(2))

    df["year"] = np.where(df["month"] <= 12, "Year 1", "Year 2")
    yearly = df.groupby("year")[indicators].mean().T
    yearly["change_pct"] = ((yearly["Year 2"] - yearly["Year 1"]) / yearly["Year 1"] * 100).round(1)
    print("\nYearly averages and percentage change:")
    print(yearly.round(2))

    print("\nCorrelation matrix:")
    print(df[["revenue_lakh", "complaints", "on_time_delivery_pct"]].corr().round(2))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["date"], df["revenue_lakh"], marker="o", label="Revenue")
    ax.plot(df["date"], df["expenses_lakh"], marker="o", label="Expenses")
    ax.set(title="Monthly revenue and expenses (synthetic data)", ylabel="Rs. lakh")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "revenue_expenses.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["date"], df["complaints"], marker="o", color="darkorange")
    ax.set(title="Monthly customer complaints (synthetic data)", ylabel="Complaints")
    ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "complaints.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["date"], df["on_time_delivery_pct"], marker="o", color="seagreen")
    ax.set(title="On-time delivery (synthetic data)", ylabel="Percent")
    ax.set_ylim(0, 100); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "delivery_performance.png", dpi=150); plt.close(fig)
    print(f"Charts saved in: {OUTPUT_DIR}")


def run_forecast_and_monitoring(df: pd.DataFrame) -> pd.DataFrame:
    """Train/test a linear energy forecast and forecast the next six months."""
    x = df[["month"]].to_numpy()
    y = df["energy_kwh"].to_numpy()
    split = 18
    model = LinearRegression().fit(x[:split], y[:split])
    test_prediction = model.predict(x[split:])
    mae = mean_absolute_error(y[split:], test_prediction)
    mape = mean_absolute_percentage_error(y[split:], test_prediction) * 100

    final_model = LinearRegression().fit(x, y)
    future_months = np.arange(len(df) + 1, len(df) + 7)
    future_energy = final_model.predict(future_months.reshape(-1, 1))
    forecast = pd.DataFrame({"month": future_months, "forecast_energy_kwh": np.maximum(future_energy, 0).round().astype(int)})
    print(f"\nEnergy holdout MAE: {mae:,.0f} kWh; MAPE: {mape:.2f}%")
    print("Next six month energy forecast:")
    print(forecast.to_string(index=False))

    observed = df[["month", "energy_kwh", "renewable_share_pct", "estimated_co2_tonnes", "co2_status"]]
    print("\nSustainability monitoring (illustrative assumptions):")
    print(observed.to_string(index=False))
    print("Months above illustrative emissions target:", df.loc[df["co2_status"] == "ALERT", "month"].tolist())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(OUTPUT_DIR / "energy_forecast.csv", index=False)
    observed.to_csv(OUTPUT_DIR / "sustainability_monitoring.csv", index=False)
    return forecast


def answer_question(question: str, df: pd.DataFrame, graph: dict[str, dict[str, Any]]) -> str:
    """A small grounded assistant; it does not call an external language model."""
    q = question.lower()
    if any(word in q for word in ("revenue", "profit", "complaint", "delivery", "energy", "renewable", "emission")):
        results = graph_search(graph, "platform", question, method="bfs")
        if results:
            return "Based on the synthetic sample data: " + " ".join(graph[n]["text"] for n in results[:2])
    if "average" in q and "energy" in q:
        return f"Average sample energy use is {df['energy_kwh'].mean():,.0f} kWh per month."
    if "alert" in q or "target" in q:
        months = df.loc[df["co2_status"] == "ALERT", "month"].tolist()
        return f"Using the illustrative assumptions, months above the emissions target are: {months}."
    return "I cannot answer that from the available sample information. Please ask about revenue, profit, complaints, delivery, energy, renewable share, or emissions."


def run_assistant_demo(df: pd.DataFrame, graph: dict[str, dict[str, Any]]) -> None:
    questions = ["What is the latest revenue?", "What is the renewable share?", "Which months trigger emissions alerts?", "What is the employee turnover?"]
    print("\nGrounded assistant demo (rule-based; no external AI service):")
    for question in questions:
        print(f"Q: {question}\nA: {answer_question(question, df, graph)}\n")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = create_sample_data()
    data = prepare_data(raw)
    data.to_csv(OUTPUT_DIR / "synthetic_enterprise_data.csv", index=False)
    print("Synthetic sample data created and saved.")
    graph = make_knowledge_base(data)
    run_search_demo(graph)
    run_analytics(data)
    run_forecast_and_monitoring(data)
    run_assistant_demo(data, graph)
    print(f"\nAll output files are in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
