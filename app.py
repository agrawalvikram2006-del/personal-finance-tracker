import os
from datetime import date

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
EXPENSES_FILE = os.path.join(DATA_DIR, "expenses.csv")

CATEGORIES = [
    "Food",
    "Transport",
    "Entertainment",
    "Utilities",
    "Healthcare",
    "Shopping",
    "Education",
    "Other",
]


def load_expenses() -> pd.DataFrame:
    if not os.path.exists(EXPENSES_FILE):
        return pd.DataFrame(columns=["date", "category", "amount", "description"])

    df = pd.read_csv(EXPENSES_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    return df.dropna(subset=["amount"])


def save_expenses(df: pd.DataFrame) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    export_df = df.copy()
    export_df["date"] = export_df["date"].dt.strftime("%Y-%m-%d")
    export_df.to_csv(EXPENSES_FILE, index=False)


def predict_monthly_savings(df: pd.DataFrame, monthly_income: float) -> dict:
    if df.empty:
        return {
            "predicted_expenses": 0.0,
            "predicted_savings": monthly_income,
            "avg_expenses": 0.0,
            "trend": "stable",
        }

    monthly = (
        df.assign(month=df["date"].dt.to_period("M"))
        .groupby("month")["amount"]
        .sum()
        .reset_index()
    )
    monthly["month_num"] = range(len(monthly))
    avg_expenses = monthly["amount"].mean()

    if len(monthly) >= 2:
        slope = (
            (monthly["amount"].iloc[-1] - monthly["amount"].iloc[0])
            / max(monthly["month_num"].iloc[-1], 1)
        )
        predicted_expenses = monthly["amount"].iloc[-1] + slope
        trend = "increasing" if slope > 0 else "decreasing" if slope < 0 else "stable"
    else:
        predicted_expenses = avg_expenses
        trend = "stable"

    predicted_expenses = max(predicted_expenses, 0)
    predicted_savings = monthly_income - predicted_expenses

    return {
        "predicted_expenses": predicted_expenses,
        "predicted_savings": predicted_savings,
        "avg_expenses": avg_expenses,
        "trend": trend,
    }


def plot_category_pie(df: pd.DataFrame) -> plt.Figure:
    category_totals = df.groupby("category")["amount"].sum().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.Set3(range(len(category_totals)))
    ax.pie(
        category_totals.values,
        labels=category_totals.index,
        autopct="%1.1f%%",
        colors=colors,
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    ax.set_title("Spending by Category", fontsize=14, fontweight="bold", pad=15)
    fig.tight_layout()
    return fig


def plot_monthly_bar(df: pd.DataFrame) -> plt.Figure:
    monthly = (
        df.assign(month=df["date"].dt.strftime("%Y-%m"))
        .groupby("month")["amount"]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(monthly["month"], monthly["amount"], color="#4C78A8", edgecolor="white")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Spending ($)")
    ax.set_title("Monthly Spending", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"${height:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return fig


def plot_category_bar(df: pd.DataFrame) -> plt.Figure:
    category_totals = df.groupby("category")["amount"].sum().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(category_totals.index, category_totals.values, color="#F58518", edgecolor="white")
    ax.set_xlabel("Total Spending ($)")
    ax.set_title("Category Breakdown", fontsize=14, fontweight="bold")

    for i, value in enumerate(category_totals.values):
        ax.text(value + max(category_totals.values) * 0.01, i, f"${value:,.0f}", va="center")

    fig.tight_layout()
    return fig


def plot_spending_trend(df: pd.DataFrame) -> plt.Figure:
    daily = df.groupby("date")["amount"].sum().reset_index()
    daily = daily.sort_values("date")
    daily["cumulative"] = daily["amount"].cumsum()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(daily["date"], daily["cumulative"], color="#54A24B", linewidth=2, marker="o", markersize=4)
    ax.fill_between(daily["date"], daily["cumulative"], alpha=0.15, color="#54A24B")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Spending ($)")
    ax.set_title("Cumulative Spending Over Time", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Personal Finance Tracker",
        page_icon="💰",
        layout="wide",
    )

    st.title("💰 Personal Finance Tracker Dashboard")
    st.markdown("Track expenses, analyze spending patterns, and predict monthly savings.")

    if "expenses" not in st.session_state:
        st.session_state.expenses = load_expenses()

    df = st.session_state.expenses

    with st.sidebar:
        st.header("Settings")
        monthly_income = st.number_input(
            "Monthly Income ($)",
            min_value=0.0,
            value=3500.0,
            step=100.0,
            help="Used to calculate predicted monthly savings.",
        )
        st.divider()
        st.subheader("Add Expense")
        expense_date = st.date_input("Date", value=date.today())
        expense_category = st.selectbox("Category", CATEGORIES)
        expense_amount = st.number_input("Amount ($)", min_value=0.01, value=10.0, step=0.01)
        expense_description = st.text_input("Description", placeholder="What was this expense for?")

        if st.button("Add Expense", type="primary", use_container_width=True):
            new_row = pd.DataFrame(
                [{
                    "date": pd.Timestamp(expense_date),
                    "category": expense_category,
                    "amount": expense_amount,
                    "description": expense_description or "—",
                }]
            )
            st.session_state.expenses = pd.concat([df, new_row], ignore_index=True)
            save_expenses(st.session_state.expenses)
            st.success(f"Added ${expense_amount:.2f} expense!")
            st.rerun()

    df = st.session_state.expenses

    if df.empty:
        st.info("No expenses recorded yet. Add your first expense using the sidebar.")
        return

    total_spent = df["amount"].sum()
    avg_daily = df.groupby("date")["amount"].sum().mean()
    num_transactions = len(df)
    top_category = df.groupby("category")["amount"].sum().idxmax()

    prediction = predict_monthly_savings(df, monthly_income)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Spent", f"${total_spent:,.2f}")
    col2.metric("Transactions", num_transactions)
    col3.metric("Avg Daily Spend", f"${avg_daily:,.2f}")
    col4.metric("Top Category", top_category)
    col5.metric(
        "Predicted Savings",
        f"${prediction['predicted_savings']:,.2f}",
        delta=f"{prediction['trend'].title()} trend",
    )

    st.divider()

    tab_track, tab_visualize, tab_predict = st.tabs(
        ["📋 Track Expenses", "📊 Spending Patterns", "🔮 Savings Prediction"]
    )

    with tab_track:
        st.subheader("Expense Records")

        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            category_filter = st.multiselect(
                "Filter by Category",
                options=sorted(df["category"].unique()),
                default=sorted(df["category"].unique()),
            )
        with filter_col2:
            date_range = st.date_input(
                "Filter by Date Range",
                value=(df["date"].min().date(), df["date"].max().date()),
                min_value=df["date"].min().date(),
                max_value=df["date"].max().date(),
            )

        filtered_df = df[df["category"].isin(category_filter)]
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start, end = date_range
            filtered_df = filtered_df[
                (filtered_df["date"].dt.date >= start) & (filtered_df["date"].dt.date <= end)
            ]

        display_df = filtered_df.copy()
        display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
        display_df["amount"] = display_df["amount"].apply(lambda x: f"${x:,.2f}")

        st.dataframe(
            display_df[["date", "category", "amount", "description"]].sort_values("date", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Manage Expenses")
        delete_options = filtered_df.reset_index().apply(
            lambda row: f"{row['date'].strftime('%Y-%m-%d')} | {row['category']} | ${row['amount']:.2f} | {row['description']}",
            axis=1,
        ).tolist()

        if delete_options:
            delete_idx = st.selectbox("Select expense to delete", range(len(delete_options)), format_func=lambda i: delete_options[i])
            if st.button("Delete Selected Expense", type="secondary"):
                original_idx = filtered_df.reset_index().loc[delete_idx, "index"]
                st.session_state.expenses = df.drop(original_idx).reset_index(drop=True)
                save_expenses(st.session_state.expenses)
                st.success("Expense deleted.")
                st.rerun()

    with tab_visualize:
        st.subheader("Spending Pattern Visualizations")

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.pyplot(plot_category_pie(df))
        with chart_col2:
            st.pyplot(plot_monthly_bar(df))

        chart_col3, chart_col4 = st.columns(2)
        with chart_col3:
            st.pyplot(plot_category_bar(df))
        with chart_col4:
            st.pyplot(plot_spending_trend(df))

        st.subheader("Category Summary")
        summary = (
            df.groupby("category")["amount"]
            .agg(["sum", "count", "mean"])
            .rename(columns={"sum": "Total", "count": "Count", "mean": "Average"})
            .sort_values("Total", ascending=False)
        )
        summary["Total"] = summary["Total"].apply(lambda x: f"${x:,.2f}")
        summary["Average"] = summary["Average"].apply(lambda x: f"${x:,.2f}")
        st.dataframe(summary, use_container_width=True)

    with tab_predict:
        st.subheader("Monthly Savings Prediction")

        pred_col1, pred_col2, pred_col3 = st.columns(3)
        pred_col1.metric("Monthly Income", f"${monthly_income:,.2f}")
        pred_col2.metric("Avg Monthly Expenses", f"${prediction['avg_expenses']:,.2f}")
        pred_col3.metric("Predicted Next Month Expenses", f"${prediction['predicted_expenses']:,.2f}")

        savings_rate = (
            (prediction["predicted_savings"] / monthly_income * 100) if monthly_income > 0 else 0
        )

        st.markdown(f"### Predicted Monthly Savings: **${prediction['predicted_savings']:,.2f}**")
        st.progress(min(max(savings_rate / 100, 0), 1), text=f"Savings Rate: {savings_rate:.1f}%")

        monthly_data = (
            df.assign(month=df["date"].dt.to_period("M").astype(str))
            .groupby("month")["amount"]
            .sum()
            .reset_index()
        )
        monthly_data["savings"] = monthly_income - monthly_data["amount"]

        fig, ax = plt.subplots(figsize=(9, 5))
        x = range(len(monthly_data))
        width = 0.35
        ax.bar([i - width / 2 for i in x], monthly_data["amount"], width, label="Expenses", color="#E45756")
        ax.bar([i + width / 2 for i in x], monthly_data["savings"], width, label="Savings", color="#54A24B")
        ax.set_xticks(list(x))
        ax.set_xticklabels(monthly_data["month"], rotation=45)
        ax.set_ylabel("Amount ($)")
        ax.set_title("Monthly Income vs Expenses & Savings", fontsize=14, fontweight="bold")
        ax.legend()
        ax.axhline(y=monthly_income, color="#4C78A8", linestyle="--", linewidth=1.5, label="Income")
        fig.tight_layout()
        st.pyplot(fig)

        if prediction["predicted_savings"] < 0:
            st.warning(
                "Your predicted expenses exceed your income. Consider reducing spending "
                f"by at least ${abs(prediction['predicted_savings']):,.2f} to break even."
            )
        elif savings_rate < 20:
            st.info(
                "Financial experts recommend saving at least 20% of income. "
                "Review your top spending categories to increase savings."
            )
        else:
            st.success("Great job! You're on track to meet recommended savings goals.")


if __name__ == "__main__":
    main()
