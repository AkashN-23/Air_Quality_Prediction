import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg') # Use Agg for saving files without display
from sktime.transformations.series.vmd import VmdTransformer

print("Loading multi-node data...")
df = pd.read_csv("Dataset/chennai_air_quality_multi_node_2024_2026.csv", index_col='Datetime', parse_dates=True)

# Sort just in case
df = df.sort_values(by=['Node_ID', 'Datetime'])

# Initialize the VMD Transformer
print("Initializing VMD Transformer (K=4, alpha=2000)...")
transformer = VmdTransformer(K=4, alpha=2000)

cleaned_dfs = []

# Process each node
for node_id, group in df.groupby('Node_ID'):
    print(f"Processing VMD for node: {node_id}")
    # Forward fill any small gaps to avoid VMD errors and copy to avoid SettingWithCopyWarning
    group = group.ffill().bfill().copy()
    
    # Apply VMD to PM2.5
    pm25_series = group['PM2_5']
    pm25_modes = transformer.fit_transform(pm25_series)
    # Sum Modes 0, 1, 2 (Use .values to avoid pandas index alignment issues since VMD returns integer index)
    pm25_clean = pm25_modes.iloc[:, 0] + pm25_modes.iloc[:, 1] + pm25_modes.iloc[:, 2]
    group['PM2_5_Clean'] = pm25_clean.values
    
    # Apply VMD to PM10
    pm10_series = group['PM10']
    pm10_modes = transformer.fit_transform(pm10_series)
    # Sum Modes 0, 1, 2
    pm10_clean = pm10_modes.iloc[:, 0] + pm10_modes.iloc[:, 1] + pm10_modes.iloc[:, 2]
    group['PM10_Clean'] = pm10_clean.values
    
    cleaned_dfs.append(group)

print("Concatenating results...")
cleaned_df = pd.concat(cleaned_dfs)

# Save the dataset
output_file = "Dataset/chennai_air_quality_cleaned.csv"
cleaned_df.to_csv(output_file)
print(f"Success! Cleaned dataset saved to {output_file}")

# Create a publication-quality figure for N1_Manali for Jan 2024
print("Generating publication-ready verification plot for N1_Manali...")
manali_jan = cleaned_df[(cleaned_df['Node_ID'] == 'N1_Manali')].loc['2024-01-01':'2024-01-31']

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# PM2.5 Plot
axes[0].plot(manali_jan.index, manali_jan['PM2_5'], color='#7f7f7f', alpha=0.5, linewidth=1.0, label=r'Raw PM$_{2.5}$ (Noisy IoT Signal)')
axes[0].plot(manali_jan.index, manali_jan['PM2_5_Clean'], color='#d62728', linewidth=1.8, label=r'Clean PM$_{2.5}$ (VMD Filtered: IMF$_1$ + IMF$_2$ + IMF$_3$)')
axes[0].set_title(r'Figure 1(a): Variational Mode Decomposition on PM$_{2.5}$ Time-Series (N1_Manali - Jan 2024)', fontsize=11, fontweight='bold', loc='left')
axes[0].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)
axes[0].set_ylabel(r'Concentration ($\mu g/m^3$)', fontsize=10)

# PM10 Plot
axes[1].plot(manali_jan.index, manali_jan['PM10'], color='#7f7f7f', alpha=0.5, linewidth=1.0, label=r'Raw PM$_{10}$ (Noisy IoT Signal)')
axes[1].plot(manali_jan.index, manali_jan['PM10_Clean'], color='#1f77b4', linewidth=1.8, label=r'Clean PM$_{10}$ (VMD Filtered: IMF$_1$ + IMF$_2$ + IMF$_3$)')
axes[1].set_title(r'Figure 1(b): Variational Mode Decomposition on PM$_{10}$ Time-Series (N1_Manali - Jan 2024)', fontsize=11, fontweight='bold', loc='left')
axes[1].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)
axes[1].set_ylabel(r'Concentration ($\mu g/m^3$)', fontsize=10)
axes[1].set_xlabel('Timestamp (Hourly IST)', fontsize=10)

# Research paper style figure caption/footnote below the axes
footnote_text = (
    r"Figure 1. Comparison of raw IoT sensor data against VMD-filtered signals for node N1_Manali (Jan 2024)." + "\n" +
    r"• Raw PM2.5 / PM10 (Gray): Unfiltered readings exhibiting high-frequency hardware jitter, environmental noise, and transient spikes." + "\n" +
    r"• Clean PM2.5 / PM10 (Red/Blue): Reconstructed signal after removing the high-frequency IMF4 noise mode via VMD decomposition." + "\n" +
    r"  This isolates the baseline trend and traffic/local dispersion modes for spatial graph neural network modeling."
)

fig.text(0.01, -0.08, footnote_text, fontsize=9.5, style='italic', verticalalignment='top',
         bbox=dict(boxstyle='square,pad=0.6', facecolor='#f8f9fa', edgecolor='#cccccc', alpha=1.0))

plt.tight_layout()
plt.savefig("vmd_decomposition.png", dpi=300, bbox_inches='tight')
print("Plot successfully saved as vmd_decomposition.png")