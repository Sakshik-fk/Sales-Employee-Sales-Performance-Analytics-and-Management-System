from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


APP_DIRECTORY = Path(__file__).resolve().parent
CSV_PATH = APP_DIRECTORY / "sales_performance.csv"
DATABASE_PATH = APP_DIRECTORY / "sales_performance_db.sqlite3"

DATA_COLUMNS = [
    "Employee_Name",
    "Gender",
    "Department",
    "Region",
    "Sales_Channel",
    "Experience_Years",
    "Working_Hours_Per_Day",
    "Calls_Made",
    "Leads_Generated",
    "Training_Level",
    "Access_to_Resources",
    "Motivation_Level",
    "Sales_Target",
    "Revenue_Generated",
    "Customer_Satisfaction",
    "Conversion_Rate",
]
NUMERIC_COLUMNS = [
    "Experience_Years",
    "Working_Hours_Per_Day",
    "Calls_Made",
    "Leads_Generated",
    "Sales_Target",
    "Revenue_Generated",
    "Customer_Satisfaction",
    "Conversion_Rate",
]
CATEGORICAL_COLUMNS = [column for column in DATA_COLUMNS if column not in NUMERIC_COLUMNS]
DERIVED_COLUMNS = ["Sales_Efficiency", "Performance_Category"]
INTEGER_COLUMNS = {"Calls_Made", "Leads_Generated"}
FIELD_LABELS = {
    "Employee_Name": "Employee name",
    "Gender": "Gender",
    "Department": "Department",
    "Region": "Region",
    "Sales_Channel": "Sales channel",
    "Experience_Years": "Experience (years)",
    "Working_Hours_Per_Day": "Working hours per day",
    "Calls_Made": "Calls made",
    "Leads_Generated": "Leads generated",
    "Training_Level": "Training level",
    "Access_to_Resources": "Access to resources",
    "Motivation_Level": "Motivation level",
    "Sales_Target": "Sales target",
    "Revenue_Generated": "Revenue generated",
    "Customer_Satisfaction": "Customer satisfaction",
    "Conversion_Rate": "Conversion rate",
}


def prepare_employee_data(raw_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Impute missing CSV values and calculate employee performance fields."""
    data = raw_data.loc[:, DATA_COLUMNS].copy()
    missing_counts = data.isna().sum()

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        median = data[column].median()
        data[column] = data[column].fillna(0 if pd.isna(median) else median)

    for column in CATEGORICAL_COLUMNS:
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)
        modes = data[column].mode()
        fill_value = modes.iloc[0] if not modes.empty else "Unknown"
        data[column] = data[column].fillna(fill_value).astype(str)

    revenue = data["Revenue_Generated"].to_numpy(dtype=float)
    target = data["Sales_Target"].to_numpy(dtype=float)
    working_hours = data["Working_Hours_Per_Day"].to_numpy(dtype=float)

    data["Sales_Efficiency"] = np.divide(
        revenue,
        working_hours,
        out=np.zeros_like(revenue),
        where=working_hours > 0,
    )
    data["Performance_Category"] = np.select(
        [revenue >= target, revenue >= target * 0.75],
        ["Excellent", "Good"],
        default="Needs Improvement",
    )
    return data, missing_counts


def initialize_database() -> pd.Series:
    """Create the employee table and seed it from the adjacent CSV if empty."""
    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {CSV_PATH}. Place sales_performance.csv beside 1.py."
        )
    raw_data = pd.read_csv(CSV_PATH)
    cleaned_data, missing_counts = prepare_employee_data(raw_data)
    column_definitions = [
        '"Employee_Name" TEXT NOT NULL',
        '"Gender" TEXT NOT NULL',
        '"Department" TEXT NOT NULL',
        '"Region" TEXT NOT NULL',
        '"Sales_Channel" TEXT NOT NULL',
        '"Experience_Years" REAL NOT NULL',
        '"Working_Hours_Per_Day" REAL NOT NULL',
        '"Calls_Made" INTEGER NOT NULL',
        '"Leads_Generated" INTEGER NOT NULL',
        '"Training_Level" TEXT NOT NULL',
        '"Access_to_Resources" TEXT NOT NULL',
        '"Motivation_Level" TEXT NOT NULL',
        '"Sales_Target" REAL NOT NULL',
        '"Revenue_Generated" REAL NOT NULL',
        '"Customer_Satisfaction" REAL NOT NULL',
        '"Conversion_Rate" REAL NOT NULL',
        '"Sales_Efficiency" REAL NOT NULL',
        '"Performance_Category" TEXT NOT NULL',
    ]

    connection = sqlite3.connect(DATABASE_PATH)
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS employees ("
            "employee_id INTEGER PRIMARY KEY AUTOINCREMENT, "
            + ", ".join(column_definitions)
            + ")"
        )
        employee_count = connection.execute(
            "SELECT COUNT(*) FROM employees"
        ).fetchone()[0]
        if employee_count == 0:
            columns = DATA_COLUMNS + DERIVED_COLUMNS
            quoted_columns = ", ".join(f'"{column}"' for column in columns)
            placeholders = ", ".join("?" for _ in columns)
            connection.executemany(
                f"INSERT INTO employees ({quoted_columns}) VALUES ({placeholders})",
                cleaned_data[columns].itertuples(index=False, name=None),
            )
        connection.commit()
        return missing_counts
    except (OSError, sqlite3.Error, pd.errors.ParserError, ValueError):
        connection.rollback()
        raise
    finally:
        connection.close()


def load_employee_records() -> pd.DataFrame:
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        return pd.read_sql_query(
            "SELECT employee_id, "
            + ", ".join(f'"{column}"' for column in DATA_COLUMNS + DERIVED_COLUMNS)
            + " FROM employees ORDER BY employee_id",
            connection,
        )
    finally:
        connection.close()


def save_employee(values: dict[str, object], employee_id: int | None = None) -> None:
    record = pd.DataFrame([{column: values[column] for column in DATA_COLUMNS}])
    enriched_record, _ = prepare_employee_data(record)
    columns = DATA_COLUMNS + DERIVED_COLUMNS
    if employee_id is None:
        quoted_columns = ", ".join(f'"{column}"' for column in columns)
        placeholders = ", ".join("?" for _ in columns)
        statement = f"INSERT INTO employees ({quoted_columns}) VALUES ({placeholders})"
        parameters = tuple(enriched_record.iloc[0][columns])
    else:
        assignments = ", ".join(f'"{column}" = ?' for column in columns)
        statement = f"UPDATE employees SET {assignments} WHERE employee_id = ?"
        parameters = tuple(enriched_record.iloc[0][columns]) + (employee_id,)

    connection = sqlite3.connect(DATABASE_PATH)
    try:
        cursor = connection.execute(statement, parameters)
        if employee_id is not None and cursor.rowcount == 0:
            raise ValueError(f"Employee ID {employee_id} was not found.")
        connection.commit()
    except (sqlite3.Error, ValueError):
        connection.rollback()
        raise
    finally:
        connection.close()


def delete_employee(employee_id: int) -> bool:
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        cursor = connection.execute(
            "DELETE FROM employees WHERE employee_id = ?", (employee_id,)
        )
        connection.commit()
        return cursor.rowcount > 0
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def employee_form_values(
    defaults: dict[str, object] | pd.Series,
    records: pd.DataFrame,
    key_prefix: str,
) -> dict[str, object]:
    values: dict[str, object] = {}
    for column in DATA_COLUMNS:
        label = FIELD_LABELS[column]
        widget_key = f"{key_prefix}_{column}"
        current_value = defaults[column]
        if column in CATEGORICAL_COLUMNS:
            available_values = sorted(
                set(records[column].dropna().astype(str).tolist())
                | {str(current_value)}
            )
            values[column] = st.selectbox(
                label,
                available_values,
                index=available_values.index(str(current_value)),
                key=widget_key,
            )
        elif column in INTEGER_COLUMNS:
            values[column] = int(
                st.number_input(
                    label,
                    min_value=0,
                    step=1,
                    value=int(current_value),
                    key=widget_key,
                )
            )
        else:
            values[column] = float(
                st.number_input(
                    label,
                    min_value=0.0,
                    step=0.1,
                    value=float(current_value),
                    format="%.3f",
                    key=widget_key,
                )
            )
    return values


def rerun_with_success(message: str) -> None:
    st.session_state["sales_performance_success"] = message
    st.rerun()


def render_add_employee_form(records: pd.DataFrame) -> None:
    form_records = records
    if records.empty:
        raw_data = pd.read_csv(CSV_PATH)
        form_records, _ = prepare_employee_data(raw_data)

    defaults = form_records.iloc[0]
    with st.form("add_employee_form"):
        values = employee_form_values(defaults, form_records, "add")
        submitted = st.form_submit_button("Add employee")
    if submitted:
        values["Employee_Name"] = str(values["Employee_Name"]).strip()
        if not values["Employee_Name"]:
            st.error("Employee name is required.")
        else:
            try:
                save_employee(values)
                rerun_with_success("Employee added successfully.")
            except (sqlite3.Error, ValueError) as error:
                st.error(f"Could not add employee: {error}")


def render_dashboard(records: pd.DataFrame) -> None:
    st.subheader("Performance dashboard")
    filter_columns = st.columns(4)
    filter_options = {
        "Gender": sorted(records["Gender"].unique().tolist()),
        "Department": sorted(records["Department"].unique().tolist()),
        "Region": sorted(records["Region"].unique().tolist()),
        "Motivation_Level": sorted(records["Motivation_Level"].unique().tolist()),
    }
    selected_filters: dict[str, str] = {}
    for column, (field, options) in zip(filter_columns, filter_options.items()):
        selected_filters[field] = column.selectbox(
            FIELD_LABELS.get(field, field.replace("_", " ")),
            ["All"] + options,
            key=f"filter_{field}",
        )

    filtered_records = records.copy()
    for field, selected_value in selected_filters.items():
        if selected_value != "All":
            filtered_records = filtered_records[
                filtered_records[field] == selected_value
            ]

    if filtered_records.empty:
        st.info("No employees match the selected filters.")
        st.dataframe(filtered_records, width="stretch")
        return

    revenue = filtered_records["Revenue_Generated"].to_numpy(dtype=float)
    target = filtered_records["Sales_Target"].to_numpy(dtype=float)
    hours = filtered_records["Working_Hours_Per_Day"].to_numpy(dtype=float)
    achieving_target = revenue >= target

    metric_columns = st.columns(4)
    metric_columns[0].metric("Average revenue", f"{np.mean(revenue):,.2f}")
    metric_columns[1].metric(
        "Average sales target",
        f"{np.mean(target):,.2f}",
    )
    metric_columns[2].metric("Average working hours", f"{np.mean(hours):.2f}")
    metric_columns[3].metric(
        "Achieving target",
        f"{np.mean(achieving_target) * 100:.1f}%",
    )
    st.caption(f"Showing {len(filtered_records)} of {len(records)} employees.")

    chart_columns = st.columns(2)
    with chart_columns[0]:
        average_by_gender = filtered_records.groupby("Gender")[
            "Revenue_Generated"
        ].mean()
        figure, axis = plt.subplots(figsize=(7, 4))
        average_by_gender.plot(kind="bar", ax=axis, color="#4f8bf9")
        axis.set_title("Average revenue by gender")
        axis.set_xlabel("Gender")
        axis.set_ylabel("Average revenue")
        axis.tick_params(axis="x", rotation=0)
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    with chart_columns[1]:
        category_order = ["Excellent", "Good", "Needs Improvement"]
        category_counts = (
            filtered_records["Performance_Category"]
            .value_counts()
            .reindex(category_order, fill_value=0)
        )
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.pie(
            category_counts,
            labels=category_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#35a66f", "#f0b429", "#e36b6b"],
        )
        axis.set_title("Employees by performance category")
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    chart_columns = st.columns(2)
    with chart_columns[0]:
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.hist(
            filtered_records["Revenue_Generated"],
            bins=12,
            color="#4f8bf9",
            edgecolor="white",
        )
        axis.set_title("Revenue distribution")
        axis.set_xlabel("Revenue generated")
        axis.set_ylabel("Number of employees")
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    with chart_columns[1]:
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.scatter(
            filtered_records["Leads_Generated"],
            filtered_records["Revenue_Generated"],
            alpha=0.75,
            color="#8064a2",
        )
        axis.set_title("Leads generated vs. revenue")
        axis.set_xlabel("Leads generated")
        axis.set_ylabel("Revenue generated")
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    st.subheader("Average revenue by training level")
    training_summary = (
        filtered_records.groupby("Training_Level", as_index=False)
        .agg(
            Average_Revenue=("Revenue_Generated", "mean"),
            Employee_Count=("employee_id", "count"),
        )
        .sort_values("Training_Level")
    )
    st.dataframe(
        training_summary.style.format({"Average_Revenue": "{:,.2f}"}),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Filtered employee records")
    st.dataframe(filtered_records, width="stretch", hide_index=True)
    st.download_button(
        "Download filtered records as CSV",
        data=filtered_records.to_csv(index=False).encode("utf-8"),
        file_name="filtered_sales_performance.csv",
        mime="text/csv",
    )


def render_employee_management(records: pd.DataFrame) -> None:
    st.subheader("Employee database management")
    if records.empty:
        st.info("The employee table is empty. Add an employee to get started.")
        render_add_employee_form(records)
        return

    add_tab, edit_tab, search_tab, delete_tab = st.tabs(
        ["Add employee", "Edit employee", "Search by ID", "Delete employee"]
    )

    with add_tab:
        render_add_employee_form(records)

    with edit_tab:
        selected_id = st.selectbox(
            "Employee ID",
            records["employee_id"].astype(int).tolist(),
            format_func=lambda value: f"Employee ID {value}",
            key="edit_employee_id",
        )
        employee = records.loc[records["employee_id"] == selected_id].iloc[0]
        with st.form("edit_employee_form"):
            values = employee_form_values(employee, records, "edit")
            submitted = st.form_submit_button("Save changes")
        if submitted:
            if not str(values["Employee_Name"]).strip():
                st.error("Employee name is required.")
            else:
                try:
                    save_employee(values, int(selected_id))
                    rerun_with_success("Employee record updated successfully.")
                except (sqlite3.Error, ValueError) as error:
                    st.error(f"Could not update employee: {error}")

    with search_tab:
        with st.form("search_employee_form"):
            search_id = st.number_input(
                "Enter employee ID",
                min_value=1,
                step=1,
                value=1,
                key="search_employee_id",
            )
            search_submitted = st.form_submit_button("Search")
        if search_submitted:
            result = records.loc[records["employee_id"] == int(search_id)]
            if result.empty:
                st.warning(f"No employee found with ID {int(search_id)}.")
            else:
                st.dataframe(result, width="stretch", hide_index=True)

    with delete_tab:
        delete_id = st.selectbox(
            "Select employee ID to delete",
            records["employee_id"].astype(int).tolist(),
            format_func=lambda value: f"Employee ID {value}",
            key="delete_employee_id",
        )
        confirm_delete = st.checkbox(
            f"Confirm deletion of employee ID {delete_id}",
            key="confirm_employee_delete",
        )
        if st.button("Delete employee", disabled=not confirm_delete):
            try:
                if delete_employee(int(delete_id)):
                    rerun_with_success("Employee deleted successfully.")
                else:
                    st.warning("The employee record no longer exists.")
            except sqlite3.Error as error:
                st.error(f"Could not delete employee: {error}")


def render_data_quality(missing_counts: pd.Series, records: pd.DataFrame) -> None:
    st.subheader("Dataset exploration and data quality")
    st.write(f"Current database records: **{len(records)}**")
    if missing_counts.empty:
        st.info(
            "The database was already initialized in an earlier run. "
            "Missing-value counts shown here are available on the initial CSV import."
        )
        return

    quality = missing_counts.rename("Missing values").to_frame()
    quality = quality[quality["Missing values"] > 0]
    if quality.empty:
        st.success("The source CSV contains no missing values.")
    else:
        st.write("Missing values found in the source CSV before cleaning:")
        st.dataframe(quality, width="stretch")
        st.caption(
            "Numeric fields are imputed with their column median; categorical "
            "fields are imputed with their most frequent value."
        )


def main() -> None:
    st.set_page_config(
        page_title="Sales Performance Analytics",
        page_icon="📊",
        layout="wide",
    )
    st.title("Sales Employee Sales Performance Analytics and Management System")
    st.caption(
        "Explore revenue, targets, sales activity, and employee records from one "
        "SQLite-backed dataset."
    )
    if "sales_performance_success" in st.session_state:
        st.success(st.session_state.pop("sales_performance_success"))

    try:
        missing_counts = initialize_database()
        records = load_employee_records()
    except (OSError, sqlite3.Error, pd.errors.ParserError, ValueError) as error:
        st.error(f"Unable to load the sales dataset or database: {error}")
        st.stop()

    dashboard_tab, management_tab, quality_tab = st.tabs(
        ["Analytics dashboard", "Manage employees", "Data quality"]
    )
    with dashboard_tab:
        render_dashboard(records)
    with management_tab:
        render_employee_management(records)
    with quality_tab:
        render_data_quality(missing_counts, records)


if __name__ == "__main__":
    main()