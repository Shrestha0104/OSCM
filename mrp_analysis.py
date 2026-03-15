import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import glob

# Set visual style
sns.set_theme(style="whitegrid")

def find_excel_file():
    """Finds the first .xlsx file in the current directory."""
    excel_files = glob.glob("*.xlsx")
    if not excel_files:
        return None
    # Prioritize the known file if it exists, otherwise take the first one
    target = '065105_EXCEL.xlsx'
    if target in excel_files:
        return target
    return excel_files[0]

def load_data(file_path):
    if not file_path or not os.path.exists(file_path):
        print(f"Error: No Excel file found. Please upload the file.")
        return None, None

    print(f"Loading data from: {file_path}")
    xls = pd.ExcelFile(file_path)

    # Load MRP(L4L) sheet
    mrp_df = pd.read_excel(xls, sheet_name='MRP(L4L)', header=None)

    # Load Cost Calculation sheet
    cost_df = pd.read_excel(xls, sheet_name='Cost Calculation')

    return mrp_df, cost_df

def extract_mrp_table(df, keyword, rows_count=6):
    """
    Extracts an MRP table from a large sheet by searching for a keyword.
    Robustly detects the 'Week' header row and the data rows.
    """
    # Find the row containing the keyword
    keyword_mask = df.stack().astype(str).str.contains(keyword, case=False, na=False).unstack()
    if not keyword_mask.any().any():
        return None

    # Get the first occurrence
    coords = np.where(keyword_mask)
    start_row = coords[0][0]

    # Find the "Week" row starting from the keyword row
    week_row_idx = -1
    for i in range(start_row, min(start_row + 10, len(df))):
        row_str = " ".join([str(val) for val in df.iloc[i].tolist()])
        if "Week" in row_str:
            week_row_idx = i
            break

    if week_row_idx == -1:
        return None

    # Identify the columns for Weeks. Usually they follow the "Week" label.
    week_label_row = df.iloc[week_row_idx]
    week_cols = []
    weeks_found = []

    # Find columns that look like week numbers
    for col_idx in range(len(df.columns)):
        val = week_label_row[col_idx]
        try:
            w_num = float(val)
            if not np.isnan(w_num):
                week_cols.append(col_idx)
                weeks_found.append(int(w_num))
        except (ValueError, TypeError):
            continue

    if not week_cols:
        return None

    # Find the label column (the one containing "Gross Requirement" etc.)
    # It's usually to the left of the week columns.
    label_col_idx = -1
    for i in range(week_row_idx + 1, min(week_row_idx + 10, len(df))):
        row_val = [str(v) for v in df.iloc[i].tolist()]
        for idx, val in enumerate(row_val):
            if any(k in val for k in ["Gross", "Requirement", "Inventory", "Order"]):
                label_col_idx = idx
                break
        if label_col_idx != -1:
            break

    if label_col_idx == -1:
        # Fallback to a common index
        label_col_idx = 2

    # Extract the data rows
    data = []
    for i in range(week_row_idx + 1, len(df)):
        label_val = df.iloc[i, label_col_idx]
        if pd.isna(label_val) or str(label_val).strip() == "" or str(label_val).strip().lower() == "nan":
            # Stop if we hit an empty row after some data
            if len(data) > 3: break
            continue

        row_label = str(label_val).strip()
        row_values = [df.iloc[i, c] for c in week_cols]
        data.append([row_label] + row_values)
        if len(data) >= 8: # Safety break
            break

    columns = ['Metric'] + [f"Week {w}" for w in weeks_found]
    table = pd.DataFrame(data, columns=columns)

    # Clean typos and standardize
    mapping = {
        'Gross Rquirement': 'Gross Requirement',
        'Gross Requirement': 'Gross Requirement',
        'Scheduled Recipt': 'Scheduled Receipt',
        'Scheduled Receipt': 'Scheduled Receipt',
        'Beginning Inventory': 'Beginning Inventory',
        'Safety Stock': 'Safety Stock',
        'Net Requirement': 'Net Requirement',
        'Planned Order Release': 'Planned Order Release'
    }
    table['Metric'] = table['Metric'].apply(lambda x: mapping.get(x, x))

    # Transpose for easier plotting
    table = table.set_index('Metric').transpose().reset_index()
    table.rename(columns={'index': 'Week'}, inplace=True)

    # Ensure numeric
    for col in table.columns:
        if col != 'Week':
            table[col] = pd.to_numeric(table[col], errors='coerce').fillna(0)

    # Calculate Planned Order Receipt (assuming L4L where Receipt = Net Requirement)
    if 'Net Requirement' in table.columns:
        table['Planned Order Receipt'] = table['Net Requirement']
    else:
        table['Planned Order Receipt'] = 0

    # Calculate Projected Inventory (Ending Inventory)
    # Projected Inventory = Beginning Inventory + Scheduled Receipt + Planned Order Receipt - Gross Requirement
    cols_needed = ['Beginning Inventory', 'Scheduled Receipt', 'Planned Order Receipt', 'Gross Requirement']
    for c in cols_needed:
        if c not in table.columns:
            table[c] = 0

    table['Projected Inventory'] = table['Beginning Inventory'] + table['Scheduled Receipt'] + table['Planned Order Receipt'] - table['Gross Requirement']

    return table

def process_costs(cost_df):
    if cost_df is None or cost_df.empty:
        return pd.DataFrame()

    # Search for header row
    header_idx = -1
    for i in range(len(cost_df)):
        row_str = " ".join([str(val) for val in cost_df.iloc[i].tolist()])
        if "Ordering Cost" in row_str:
            header_idx = i
            break

    if header_idx == -1:
        return pd.DataFrame()

    costs = cost_df.iloc[header_idx+1:].copy()
    costs.columns = cost_df.iloc[header_idx]

    # Standardize column names
    col_mapping = {
        'Item': 'Item',
        'Ordering Cost': 'OrderingCost',
        'Unit Cost': 'UnitCost',
        'Holding Cost %': 'HoldingCostPct',
        'Holding Cost per Unit': 'HoldingCostPerUnit'
    }
    costs = costs.rename(columns=col_mapping)

    # Keep only relevant rows (usually the 3 components)
    costs = costs.dropna(subset=['Item', 'OrderingCost'])
    costs = costs[costs['Item'].isin(['Motor Assembly', 'Filter Unit', 'Control Board'])]

    costs['OrderingCost'] = pd.to_numeric(costs['OrderingCost'], errors='coerce')
    costs['HoldingCostPerUnit'] = pd.to_numeric(costs['HoldingCostPerUnit'], errors='coerce')

    return costs

def generate_static_charts(sap_x1, ma, cb, fu, costs):
    if sap_x1 is None:
        print("Warning: SAP-X1 data missing. Skipping static charts.")
        return

    # 1. Demand Trend for SAP-X1
    plt.figure(figsize=(10, 5))
    plt.plot(sap_x1['Week'], sap_x1['Gross Requirement'], marker='o', linewidth=2, color='b')
    plt.title('Weekly Demand Trend - SAP-X1', fontsize=14)
    plt.xlabel('Week', fontsize=12)
    plt.ylabel('Demand (Units)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('demand_trend_sapx1.png')
    plt.show()

    # 2. Inventory Levels
    plt.figure(figsize=(10, 5))
    plt.plot(sap_x1['Week'], sap_x1['Projected Inventory'], marker='s', label='SAP-X1')
    if ma is not None: plt.plot(ma['Week'], ma['Projected Inventory'], marker='^', label='Motor Assembly')
    if cb is not None: plt.plot(cb['Week'], cb['Projected Inventory'], marker='v', label='Control Board')
    if fu is not None: plt.plot(fu['Week'], fu['Projected Inventory'], marker='d', label='Filter Unit')
    plt.title('Projected Inventory Levels Across Weeks', fontsize=14)
    plt.xlabel('Week', fontsize=12)
    plt.ylabel('Inventory (Units)', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('inventory_levels.png')
    plt.show()

    # 3. Order Planning (Receipts vs Releases) for SAP-X1
    plt.figure(figsize=(12, 5))
    x = np.arange(len(sap_x1['Week']))
    width = 0.35
    plt.bar(x - width/2, sap_x1['Planned Order Receipt'], width, label='Planned Order Receipt', color='skyblue')
    plt.bar(x + width/2, sap_x1['Planned Order Release'], width, label='Planned Order Release', color='orange')
    plt.title('Order Planning: Receipts vs Releases (SAP-X1)', fontsize=14)
    plt.xlabel('Week', fontsize=12)
    plt.ylabel('Units', fontsize=12)
    plt.xticks(x, sap_x1['Week'])
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('order_planning_sapx1.png')
    plt.show()

    # 4. Component Comparison (Gross Requirements)
    plt.figure(figsize=(12, 5))
    comp_dict = {'Week': sap_x1['Week']}
    if ma is not None: comp_dict['Motor Assembly'] = ma['Gross Requirement']
    if fu is not None: comp_dict['Filter Unit'] = fu['Gross Requirement']
    if cb is not None: comp_dict['Control Board'] = cb['Gross Requirement']

    comp_data = pd.DataFrame(comp_dict)
    comp_melted = comp_data.melt(id_vars='Week', var_name='Component', value_name='Requirement')
    sns.barplot(data=comp_melted, x='Week', y='Requirement', hue='Component')
    plt.title('Component Requirement Comparison', fontsize=14)
    plt.xlabel('Week', fontsize=12)
    plt.ylabel('Gross Requirement (Units)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('component_comparison.png')
    plt.show()

    # 5. Cost Comparison
    if costs is not None and not costs.empty:
        summary_costs = []
        components_list = [('Motor Assembly', ma), ('Control Board', cb), ('Filter Unit', fu)]

        for name, df in components_list:
            if df is None: continue
            comp_cost_info = costs[costs['Item'] == name]
            if comp_cost_info.empty: continue

            ord_cost = comp_cost_info['OrderingCost'].values[0]
            h_cost_per_unit = comp_cost_info['HoldingCostPerUnit'].values[0]

            releases = (df['Planned Order Release'] > 0).sum()
            total_ord_cost = releases * ord_cost
            total_hold_cost = df['Projected Inventory'].sum() * h_cost_per_unit

            summary_costs.append({'Component': name, 'Type': 'Ordering Cost', 'Value': total_ord_cost})
            summary_costs.append({'Component': name, 'Type': 'Holding Cost', 'Value': total_hold_cost})

        cost_summary_df = pd.DataFrame(summary_costs)
        if not cost_summary_df.empty:
            plt.figure(figsize=(10, 5))
            sns.barplot(data=cost_summary_df, x='Component', y='Value', hue='Type')
            plt.title('Ordering vs Holding Cost Comparison', fontsize=14)
            plt.xlabel('Component', fontsize=12)
            plt.ylabel('Total Cost ($)', fontsize=12)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout()
            plt.savefig('cost_comparison.png')
            plt.show()

def generate_interactive_dashboard(sap_x1, ma, cb, fu):
    if sap_x1 is None:
        return

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=("Weekly Demand Visualization (SAP-X1)", "Inventory Trend (All Items)", "Planned Order Releases"),
        vertical_spacing=0.1
    )

    fig.add_trace(go.Scatter(x=sap_x1['Week'], y=sap_x1['Gross Requirement'], mode='lines+markers', name='Demand (SAP-X1)'), row=1, col=1)

    for item, name in [(sap_x1, 'SAP-X1'), (ma, 'MA'), (cb, 'CB'), (fu, 'FU')]:
        if item is not None:
            fig.add_trace(go.Scatter(x=item['Week'], y=item['Projected Inventory'], mode='lines+markers', name=f'Inv ({name})'), row=2, col=1)

    for item, name in [(sap_x1, 'SAP-X1'), (ma, 'MA'), (cb, 'CB'), (fu, 'FU')]:
        if item is not None:
            fig.add_trace(go.Bar(x=item['Week'], y=item['Planned Order Release'], name=f'Release ({name})'), row=3, col=1)

    fig.update_layout(height=900, width=1000, title_text="MRP Interactive Dashboard", showlegend=True)
    fig.update_xaxes(title_text="Week")
    fig.update_yaxes(title_text="Units")

    fig.write_html("mrp_dashboard.html")
    # fig.show() # Disabled for headless environments, but works in Colab

def main():
    file_path = find_excel_file()
    mrp_raw, cost_raw = load_data(file_path)

    if mrp_raw is None:
        return

    # Extract tables
    sap_x1 = extract_mrp_table(mrp_raw, "SAP-X1")
    if sap_x1 is None:
        sap_x1 = extract_mrp_table(mrp_raw, "SAP-XI") # Fallback to typo

    ma = extract_mrp_table(mrp_raw, "Motor Assembly")
    cb = extract_mrp_table(mrp_raw, "Control Board")
    fu = extract_mrp_table(mrp_raw, "Filter Unit")

    costs = process_costs(cost_raw)

    # Generate charts
    generate_static_charts(sap_x1, ma, cb, fu, costs)
    generate_interactive_dashboard(sap_x1, ma, cb, fu)

    # Data summary
    print("\n" + "="*50)
    print("MRP DATA SUMMARY")
    print("="*50)
    items = [("SAP-X1 (Final Product)", sap_x1), ("Motor Assembly (MA)", ma),
             ("Control Board (CB)", cb), ("Filter Unit (FU)", fu)]

    for label, df in items:
        if df is not None:
            print(f"\n{label}:")
            cols = ['Week', 'Gross Requirement', 'Net Requirement', 'Planned Order Release', 'Projected Inventory']
            print(df[[c for c in cols if c in df.columns]])

    if not costs.empty:
        print("\n" + "="*50)
        print("COST SUMMARY")
        print("="*50)
        print(costs[['Item', 'OrderingCost', 'HoldingCostPerUnit']])

if __name__ == "__main__":
    main()
