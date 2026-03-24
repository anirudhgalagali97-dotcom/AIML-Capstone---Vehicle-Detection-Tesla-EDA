"""
Part 2: Tesla Autopilot Data Analysis - Deep-Dive EDA
Enhanced analysis with comprehensive data cleaning and visualization
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Set style
sns.set_theme(style="whitegrid")
plt.style.use('seaborn-v0_8-whitegrid')


def load_and_initial_inspection(file_path='Tesla-Deaths.csv'):
    """Load data and perform initial inspection"""
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return None
    
    # Try different filename variations
    if not os.path.exists(file_path):
        if os.path.exists("Tesla - Deaths.csv"):
            file_path = "Tesla - Deaths.csv"
        elif os.path.exists("Tesla-Deaths.csv"):
            file_path = "Tesla-Deaths.csv"
    
    try:
        df = pd.read_csv(file_path)
        print("="*60)
        print("   DATASET LOADED SUCCESSFULLY")
        print("="*60)
        print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"\nColumns: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return None


def data_pruning_and_cleaning(df):
    """
    Task 1: Data Pruning & Cleaning
    - Identify and drop columns with zero variance
    - Drop columns with too many nulls
    - Drop purely administrative columns (Source, Note)
    """
    print("\n" + "="*60)
    print("   TASK 1: DATA PRUNING & CLEANING")
    print("="*60)
    
    original_cols = df.columns.tolist()
    
    # 1. Identify columns with zero variance (all same value)
    zero_var_cols = []
    for col in df.columns:
        if df[col].nunique() <= 1:
            zero_var_cols.append(col)
    
    print(f"\n📊 Columns with zero/one variance: {zero_var_cols}")
    
    # 2. Identify columns with too many nulls (>50%)
    high_null_cols = []
    for col in df.columns:
        null_pct = df[col].isnull().sum() / len(df) * 100
        if null_pct > 50:
            high_null_cols.append((col, round(null_pct, 2)))
    
    print(f"\n📊 Columns with >50% nulls: {[c[0] for c in high_null_cols]}")
    for col, pct in high_null_cols:
        print(f"   - {col}: {pct}% null")
    
    # 3. Identify administrative columns
    admin_cols = ['Source', 'Note', 'Deceased 1', 'Deceased 2', 'Deceased 3', 'Deceased 4']
    existing_admin_cols = [col for col in admin_cols if col in df.columns]
    
    print(f"\n📊 Administrative columns to drop: {existing_admin_cols}")
    
    # 4. Clean numeric columns - convert to proper types
    numeric_cols = ['Deaths', 'Tesla driver', 'Tesla Occupant', 'Other vehicle', 
                   'Cyclists/ Peds', 'TSLA+cycl / peds', 'Verifed Tesla Autopilot Deaths',
                   'Verifed Tesla Autopilot Deaths + All Deaths Reported to NHSTA SGO']
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # 5. Convert Date to datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['DayOfWeek'] = df['Date'].dt.dayofweek
    
    # Drop identified columns
    cols_to_drop = list(set(zero_var_cols + [c[0] for c in high_null_cols] + existing_admin_cols))
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    
    df_cleaned = df.drop(columns=cols_to_drop, errors='ignore')
    
    print(f"\n✅ Dropped {len(cols_to_drop)} columns")
    print(f"   Remaining columns: {list(df_cleaned.columns)}")
    
    return df_cleaned


def spatiotemporal_analysis(df):
    """
    Task 2: Spatiotemporal Analysis
    - Events per year
    - Average events per day for each state and country
    - Faceted time-series chart for top 5 states
    """
    print("\n" + "="*60)
    print("   TASK 2: SPATIOTEMPORAL ANALYSIS")
    print("="*60)
    
    # Events per year
    if 'Year' in df.columns:
        yearly = df.groupby('Year').size().reset_index(name='Total Events')
        print("\n📅 Events per Year:")
        print(yearly.to_string(index=False))
        
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        sns.lineplot(data=yearly, x='Year', y='Total Events', marker='o', linewidth=2)
        plt.title('Total Events per Year', fontsize=12, fontweight='bold')
        plt.xlabel('Year')
        plt.ylabel('Number of Events')
        plt.tight_layout()
    
    # Average events per day by country
    if 'Country' in df.columns and 'Date' in df.columns:
        # Filter valid dates
        df_dates = df[df['Date'].notna()].copy()
        
        country_daily = df_dates.groupby(['Country', 'Date']).size().reset_index(name='Daily_Count')
        country_avg = country_daily.groupby('Country')['Daily_Count'].mean().reset_index()
        country_avg = country_avg.sort_values('Daily_Count', ascending=False).head(10)
        
        print("\n🌍 Average Events per Day by Country (Top 10):")
        print(country_avg.to_string(index=False))
        
        plt.figure(figsize=(12, 5))
        sns.barplot(data=country_avg, y='Country', x='Daily_Count', palette='viridis')
        plt.title('Average Events per Day by Country (Top 10)', fontsize=12, fontweight='bold')
        plt.xlabel('Average Events per Day')
        plt.ylabel('Country')
        plt.tight_layout()
    
    # Average events per day by state
    if 'State' in df.columns and 'Date' in df.columns:
        df_dates = df[df['Date'].notna()].copy()
        
        state_daily = df_dates.groupby(['State', 'Date']).size().reset_index(name='Daily_Count')
        state_avg = state_daily.groupby('State')['Daily_Count'].mean().reset_index()
        state_avg = state_avg.sort_values('Daily_Count', ascending=False).head(10)
        
        print("\n🗺️  Average Events per Day by State (Top 10):")
        print(state_avg.to_string(index=False))
    
    # Faceted time-series for top 5 states
    if 'State' in df.columns and 'Year' in df.columns:
        top_states = df['State'].value_counts().head(5).index.tolist()
        df_top = df[df['State'].isin(top_states)]
        
        state_yearly = df_top.groupby(['State', 'Year']).size().reset_index(name='Events')
        
        plt.figure(figsize=(14, 8))
        g = sns.FacetGrid(state_yearly, col='State', col_wrap=3, height=4, sharex=True)
        g.map_dataframe(sns.lineplot, x='Year', y='Events', marker='o')
        g.set_axis_labels('Year', 'Number of Events')
        g.set_titles(col_template='{col_name}')
        plt.suptitle('Time Series of Events by Top 5 States', y=1.02, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    plt.show()
    return df


def fatality_proportions(df):
    """
    Task 3: Fatality Proportions
    - Calculate percentage of total accidents where Tesla driver died
    - Calculate proportion of events where one or more occupants died
    """
    print("\n" + "="*60)
    print("   TASK 3: FATALITY PROPORTIONS")
    print("="*60)
    
    total_events = len(df)
    
    # Tesla driver deaths
    if 'Tesla driver' in df.columns:
        driver_deaths = (df['Tesla driver'] > 0).sum()
        driver_pct = (driver_deaths / total_events) * 100
        
        print(f"\n👤 Tesla Driver Deaths:")
        print(f"   Total events where driver died: {driver_deaths}")
        print(f"   Percentage: {driver_pct:.2f}%")
    
    # Tesla occupant deaths
    if 'Tesla Occupant' in df.columns:
        occupant_deaths = (df['Tesla Occupant'] > 0).sum()
        occupant_pct = (occupant_deaths / total_events) * 100
        
        print(f"\n👥 Tesla Occupant Deaths:")
        print(f"   Total events where occupant died: {occupant_deaths}")
        print(f"   Percentage: {occupant_pct:.2f}%")
    
    # Total deaths
    if 'Deaths' in df.columns:
        total_deaths = df['Deaths'].sum()
        print(f"\n💀 Total Deaths: {int(total_deaths)}")
        
        # Death distribution
        death_dist = df['Deaths'].value_counts().sort_index().head(10)
        print(f"\n📊 Death Distribution:")
        for deaths, count in death_dist.items():
            print(f"   {int(deaths)} death(s): {count} events")
    
    # One or more occupants died
    if 'Tesla driver' in df.columns and 'Tesla Occupant' in df.columns:
        any_occupant_died = ((df['Tesla driver'] > 0) | (df['Tesla Occupant'] > 0)).sum()
        any_occupant_pct = (any_occupant_died / total_events) * 100
        
        print(f"\n✅ Events where one or more occupants died: {any_occupant_died} ({any_occupant_pct:.2f}%)")
        
        # Visualization
        plt.figure(figsize=(10, 6))
        categories = ['Driver Died', 'Occupant Died', 'Any Occupant Died']
        values = [driver_deaths, occupant_deaths, any_occupant_died]
        percentages = [driver_pct, occupant_pct, any_occupant_pct]
        
        bars = plt.bar(categories, values, color=['#e74c3c', '#3498db', '#2ecc71'])
        plt.title('Fatality Proportions in Tesla Accidents', fontsize=14, fontweight='bold')
        plt.ylabel('Number of Events')
        
        for bar, pct in zip(bars, percentages):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}\n({pct:.1f}%)',
                    ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    return df


def vulnerable_road_users_analysis(df):
    """
    Task 4: Vulnerable Road Users (Cyclists/Pedestrians)
    - Distribution of events involving cyclist or pedestrian
    - Cross-tabulation: occupant death vs cyclist/pedestrian involvement
    """
    print("\n" + "="*60)
    print("   TASK 4: VULNERABLE ROAD USERS ANALYSIS")
    print("="*60)
    
    # Check for cyclist/pedestrian column
    cyclist_col = None
    for col in ['Cyclists/ Peds', 'TSLA+cycl / peds']:
        if col in df.columns:
            cyclist_col = col
            break
    
    if cyclist_col:
        # Filter events with cyclists/pedestrians
        has_cyclist_ped = df[cyclist_col] > 0
        cyclist_events = df[has_cyclist_ped]
        
        print(f"\n🚴 Events involving Cyclists/Pedestrians:")
        print(f"   Total events: {len(df)}")
        print(f"   Events with cyclist/ped: {len(cyclist_events)}")
        print(f"   Percentage: {(len(cyclist_events)/len(df))*100:.2f}%")
        
        # Distribution of cyclist/ped counts
        cyclist_dist = cyclist_events[cyclist_col].value_counts().sort_index()
        print(f"\n📊 Cyclist/Pedestrian Count Distribution:")
        for count, freq in cyclist_dist.items():
            print(f"   {int(count)} cyclist(s)/ped(s): {freq} events")
    
    # Cross-tabulation: Tesla occupant death vs cyclist/pedestrian
    if 'Cyclists/ Peds' in df.columns:
        # Create binary columns
        df['Has_Cyclist_Ped'] = df['Cyclists/ Peds'] > 0
        df['Occupant_Died'] = (df['Tesla driver'] > 0) | (df['Tesla Occupant'] > 0)
        
        # Cross-tabulation
        crosstab = pd.crosstab(df['Occupant_Died'], df['Has_Cyclist_Ped'], 
                               margins=True, margins_name='Total')
        crosstab.index = ['No Occupant Death', 'Occupant Death', 'Total']
        crosstab.columns = ['No Cyclist/Ped', 'Has Cyclist/Ped', 'Total']
        
        print(f"\n📊 Cross-Tabulation: Occupant Death vs Cyclist/Pedestrian")
        print(crosstab)
        
        # Visualization
        plt.figure(figsize=(10, 6))
        ct_plot = pd.crosstab(df['Has_Cyclist_Ped'], df['Occupant_Died'], normalize='index')
        ct_plot.index = ['No Cyclist/Pedestrian', 'Has Cyclist/Pedestrian']
        ct_plot.columns = ['No Occupant Died', 'Occupant Died']
        
        sns.heatmap(ct_plot, annot=True, fmt='.2%', cmap='Blues', cbar_kws={'label': 'Proportion'})
        plt.title('Occupant Death Rate by Cyclist/Pedestrian Involvement', fontsize=12, fontweight='bold')
        plt.xlabel('Occupant Death')
        plt.ylabel('Cyclist/Pedestrian Involved')
        plt.tight_layout()
        plt.show()
        
        # Calculate percentage
        if True in ct_plot.index:
            death_rate_with = ct_plot.loc['Has Cyclist/Pedestrian', 'Occupant Died'] if 'Occupant Died' in ct_plot.columns else 0
            death_rate_without = ct_plot.loc['No Cyclist/Pedestrian', 'Occupant Died'] if 'Occupant Died' in ct_plot.columns else 0
            
            print(f"\n📈 Key Insight:")
            print(f"   Occupant death rate WITH cyclist/ped: {death_rate_with*100:.1f}%")
            print(f"   Occupant death rate WITHOUT cyclist/ped: {death_rate_without*100:.1f}%")
    
    return df


def autopilot_verification_analysis(df):
    """
    Task 5: Autopilot Verification
    - Distribution of verified autopilot deaths vs unconfirmed
    - Grouped by Model
    """
    print("\n" + "="*60)
    print("   TASK 5: AUTOPILOT VERIFICATION ANALYSIS")
    print("="*60)
    
    # Check for autopilot column
    ap_col = None
    for col in ['Verifed Tesla Autopilot Deaths', 'Verified Tesla Autopilot Deaths', 
                'Verifed Tesla Autopilot Deaths + All Deaths Reported to NHSTA SGO']:
        if col in df.columns:
            ap_col = col
            break
    
    if ap_col:
        # Total verified autopilot deaths
        total_ap_deaths = df[ap_col].sum()
        print(f"\n🤖 Total Verified Autopilot Deaths: {int(total_ap_deaths)}")
        
        # Non-autopilot deaths
        if 'Deaths' in df.columns:
            non_ap_deaths = df['Deaths'].sum() - total_ap_deaths
            print(f"   Non-Autopilot Deaths: {int(non_ap_deaths)}")
        
        # Distribution by verification status
        df['Autopilot_Verified'] = df[ap_col] > 0
        
        verified_count = df['Autopilot_Verified'].sum()
        unverified_count = len(df) - verified_count
        
        print(f"\n📊 Events by Autopilot Status:")
        print(f"   Verified Autopilot: {verified_count} events")
        print(f"   Non-Autopilot/Unverified: {unverified_count} events")
    
    # Group by Model
    if 'Model' in df.columns:
        model_stats = df.groupby('Model').agg({
            'Deaths': 'sum' if 'Deaths' in df.columns else 'count',
            'Autopilot_Verified': 'sum' if 'Autopilot_Verified' in df.columns else lambda x: (x > 0).sum()
        }).reset_index()
        
        if 'Autopilot_Verified' in model_stats.columns:
            model_stats.columns = ['Model', 'Total_Deaths', 'Autopilot_Events']
            model_stats = model_stats.sort_values('Autopilot_Events', ascending=False)
            
            print(f"\n📊 Autopilot Events by Model:")
            print(model_stats.to_string(index=False))
            
            # Visualization
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Bar chart: Autopilot events by model
            axes[0].barh(model_stats['Model'], model_stats['Autopilot_Events'], color='#3498db')
            axes[0].set_xlabel('Number of Autopilot Events')
            axes[0].set_title('Autopilot Events by Tesla Model', fontsize=12, fontweight='bold')
            axes[0].invert_yaxis()
            
            # Pie chart: Verified vs Unverified
            sizes = [verified_count, unverified_count]
            labels = ['Verified Autopilot', 'Non-Autopilot/\nUnverified']
            colors = ['#2ecc71', '#95a5a6']
            explode = (0.05, 0)
            
            axes[1].pie(sizes, explode=explode, labels=labels, colors=colors,
                       autopct='%1.1f%%', shadow=True, startangle=90)
            axes[1].set_title('Autopilot Verification Distribution', fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            plt.show()
    
    return df


def run_full_analysis():
    """Run complete Tesla Autopilot analysis"""
    print("\n" + "="*60)
    print("   TESLA AUTOPILOT DEEP-DIVE EDA")
    print("="*60)
    
    # Load data
    df = load_and_initial_inspection()
    if df is None:
        return
    
    # Task 1: Data Pruning & Cleaning
    df = data_pruning_and_cleaning(df)
    
    # Task 2: Spatiotemporal Analysis
    df = spatiotemporal_analysis(df)
    
    # Task 3: Fatality Proportions
    df = fatality_proportions(df)
    
    # Task 4: Vulnerable Road Users
    df = vulnerable_road_users_analysis(df)
    
    # Task 5: Autopilot Verification
    df = autopilot_verification_analysis(df)
    
    print("\n" + "="*60)
    print("   ANALYSIS COMPLETE!")
    print("="*60)
    
    plt.show()
    return df


if __name__ == "__main__":
    run_full_analysis()
