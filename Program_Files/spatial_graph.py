import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import math

print("Loading cleaned multi-node dataset...")
df = pd.read_csv("Dataset/chennai_air_quality_cleaned.csv", index_col='Datetime', parse_dates=True)

# Node list and coordinates
nodes_info = {
    "N1_Manali": (13.1654, 80.2608),       # Industrial North
    "N2_Nungambakkam": (13.0614, 80.2427), # Commercial Central
    "N3_Velachery": (12.9774, 80.2227),    # Residential South
    "N4_BesantNagar": (12.9996, 80.2678),  # Coastal East
    "N5_Ambattur": (13.1143, 80.1548)      # Industrial West
}

node_names = list(nodes_info.keys())
num_nodes = len(node_names)

# Haversine distance function (in kilometers)
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0  # Earth radius in km
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

# Bearing angle calculation (in radians, measured clockwise from North: 0 to 2pi)
def calculate_bearing(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    bearing = math.atan2(y, x)
    return (bearing + 2 * math.pi) % (2 * math.pi)

# 1. Compute Static Distance (D) and Bearing (Theta) Matrices
print("Computing Geodesic Distance and Bearing Matrices...")
D = np.zeros((num_nodes, num_nodes))
Theta = np.zeros((num_nodes, num_nodes))

for i in range(num_nodes):
    for j in range(num_nodes):
        if i != j:
            lat1, lon1 = nodes_info[node_names[i]]
            lat2, lon2 = nodes_info[node_names[j]]
            D[i, j] = haversine_distance(lat1, lon1, lat2, lon2)
            Theta[i, j] = calculate_bearing(lat1, lon1, lat2, lon2)

sigma = np.std(D[D > 0]) # Scaling factor

# 2. Extract pivot timestamps (hourly)
timestamps = sorted(df.index.unique())
num_timesteps = len(timestamps)

# Pivot features into 3D matrices [Timesteps, Nodes, Features]
feature_cols = ['PM2_5_Clean', 'PM10_Clean', 'Wind_Speed_10m', 'Wind_Direction_10m', 'CO', 'NO2', 'SO2', 'O3']
num_features = len(feature_cols)

print("Pivoting data to spatial tensor format...")
tensor_data = np.zeros((num_timesteps, num_nodes, num_features))
wind_dir_tensor = np.zeros((num_timesteps, num_nodes))

for i, node in enumerate(node_names):
    node_df = df[df['Node_ID'] == node].reindex(timestamps).ffill().bfill()
    tensor_data[:, i, :] = node_df[feature_cols].values
    wind_dir_tensor[:, i] = node_df['Wind_Direction_10m'].values

# 3. Calculate Dynamic Wind-Aware Adjacency Matrix A(t)
print("Calculating Dynamic Adjacency Matrices A(t)...")
A_dynamic = np.zeros((num_timesteps, num_nodes, num_nodes))

for t in range(num_timesteps):
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                A_dynamic[t, i, j] = 1.0 # Self-loop
            else:
                wind_dir_rad = math.radians(wind_dir_tensor[t, i])
                # Spatial distance decay * wind direction cosine alignment
                dist_factor = math.exp(-(D[i, j]**2) / (sigma**2))
                wind_alignment = max(0.0, math.cos(Theta[i, j] - wind_dir_rad))
                A_dynamic[t, i, j] = dist_factor * wind_alignment

# 4. Construct Sliding Window Sequences (Window = 24h, Horizon = 24h)
print("Constructing Sliding Window Tensors for PyTorch...")
window_size = 24
pred_horizon = 24

X_list, Y_list, A_list = [], [], []

for t in range(num_timesteps - window_size - pred_horizon + 1):
    X_window = tensor_data[t : t + window_size, :, :]
    Y_window = tensor_data[t + window_size : t + window_size + pred_horizon, :, 0:1] # Target: PM2.5 Clean
    A_window = A_dynamic[t : t + window_size, :, :]
    
    X_list.append(X_window)
    Y_list.append(Y_window)
    A_list.append(A_window)

X_tensor = torch.tensor(np.array(X_list), dtype=torch.float16)
Y_tensor = torch.tensor(np.array(Y_list), dtype=torch.float16)
A_tensor = torch.tensor(np.array(A_list), dtype=torch.float16)

print(f"Generated Dataset Tensors: X={X_tensor.shape}, Y={Y_tensor.shape}, A={A_tensor.shape}")
torch.save({'X': X_tensor, 'Y': Y_tensor, 'A': A_tensor, 'node_names': node_names, 'distance_matrix': D}, "Dataset/chennai_graph_dataset.pt")
print("Saved dataset to Dataset/chennai_graph_dataset.pt")

# =========================================================================
# RESEARCH PAPER FIGURES GENERATION
# =========================================================================
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# FIGURE 2: Spatial Nodes Map & Distance Vectors
print("Generating Figure 2: Spatial Nodes Map...")
fig, ax = plt.subplots(figsize=(10, 8))

lats = [coords[0] for coords in nodes_info.values()]
lons = [coords[1] for coords in nodes_info.values()]

ax.scatter(lons, lats, color='#d62728', s=180, zorder=5, edgecolor='black', linewidth=1.5, label='IoT Monitoring Nodes')

for i, name in enumerate(node_names):
    ax.annotate(f"{name}\n({lats[i]:.4f}, {lons[i]:.4f})", (lons[i], lats[i]), 
                xytext=(8, 8), textcoords='offset points', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#999999', alpha=0.85))

# Draw pairwise distance connections
for i in range(num_nodes):
    for j in range(i+1, num_nodes):
        ax.plot([lons[i], lons[j]], [lats[i], lats[j]], 'k--', alpha=0.3, linewidth=1.0)
        mid_lon = (lons[i] + lons[j]) / 2
        mid_lat = (lats[i] + lats[j]) / 2
        ax.text(mid_lon, mid_lat, f"{D[i, j]:.1f}km", fontsize=8, color='#333333', 
                ha='center', va='center', bbox=dict(boxstyle='round,pad=0.15', facecolor='#f0f0f0', edgecolor='none', alpha=0.7))

ax.set_title("Figure 2: Geographical Layout of Chennai IoT Air Quality Monitoring Network", fontsize=12, fontweight='bold', loc='left')
ax.set_xlabel("Longitude (°E)", fontsize=10)
ax.set_ylabel("Latitude (°N)", fontsize=10)
ax.grid(True, linestyle=':', alpha=0.6)
ax.legend(loc='upper right')

footnote_fig2 = (
    r"Figure 2. Spatial node layout and pairwise geodesic distances ($d_{ij}$) across Chennai." + "\n" +
    r"• Node Locations: N1_Manali (North Industrial), N2_Nungambakkam (Central Commercial), N3_Velachery (South Residential)," + "\n" +
    r"  N4_BesantNagar (Coastal East), and N5_Ambattur (West Industrial)." + "\n" +
    r"• Geodesic Connections (Dashed): Haversine distance matrix values $D_{ij}$ used to calculate spatial Gaussian decay $\exp(-d_{ij}^2/\sigma^2)$."
)

fig.text(0.01, -0.06, footnote_fig2, fontsize=9, style='italic', verticalalignment='top',
         bbox=dict(boxstyle='square,pad=0.5', facecolor='#f8f9fa', edgecolor='#cccccc', alpha=1.0))

plt.tight_layout()
plt.savefig("spatial_nodes_map.png", dpi=300, bbox_inches='tight')

# FIGURE 3: Dynamic Wind Adjacency Heatmaps
print("Generating Figure 3: Wind Adjacency Heatmaps...")
fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# Find sample index for NE wind (~45 degrees) and SW wind (~225 degrees)
ne_idx = np.argmin(np.abs(wind_dir_tensor[:, 0] - 45))
sw_idx = np.argmin(np.abs(wind_dir_tensor[:, 0] - 225))

im1 = axes[0].imshow(A_dynamic[ne_idx], cmap='YlOrRd', vmin=0, vmax=1)
axes[0].set_title(f"Figure 3(a): Adjacency Matrix A(t) under North-East Wind\n(Wind Dir: {wind_dir_tensor[ne_idx, 0]:.1f}° @ {timestamps[ne_idx].strftime('%Y-%m-%d %H:%M')})", fontsize=10, fontweight='bold')
axes[0].set_xticks(range(num_nodes))
axes[0].set_yticks(range(num_nodes))
axes[0].set_xticklabels([n.split('_')[1] for n in node_names], rotation=30)
axes[0].set_yticklabels([n.split('_')[1] for n in node_names])

for i in range(num_nodes):
    for j in range(num_nodes):
        axes[0].text(j, i, f"{A_dynamic[ne_idx, i, j]:.2f}", ha="center", va="center", color="black" if A_dynamic[ne_idx, i, j] < 0.6 else "white", fontsize=8)

im2 = axes[1].imshow(A_dynamic[sw_idx], cmap='YlOrRd', vmin=0, vmax=1)
axes[1].set_title(f"Figure 3(b): Adjacency Matrix A(t) under South-West Wind\n(Wind Dir: {wind_dir_tensor[sw_idx, 0]:.1f}° @ {timestamps[sw_idx].strftime('%Y-%m-%d %H:%M')})", fontsize=10, fontweight='bold')
axes[1].set_xticks(range(num_nodes))
axes[1].set_yticks(range(num_nodes))
axes[1].set_xticklabels([n.split('_')[1] for n in node_names], rotation=30)
axes[1].set_yticklabels([n.split('_')[1] for n in node_names])

for i in range(num_nodes):
    for j in range(num_nodes):
        axes[1].text(j, i, f"{A_dynamic[sw_idx, i, j]:.2f}", ha="center", va="center", color="black" if A_dynamic[sw_idx, i, j] < 0.6 else "white", fontsize=8)

fig.colorbar(im2, ax=axes, shrink=0.8, label=r"Dynamic Spatial Coupling Weight $A_{ij}(t)$")

footnote_fig3 = (
    r"Figure 3. Dynamic Adjacency Matrix $A_{ij}(t) = \exp(-d_{ij}^2/\sigma^2) \cdot \max(0, \cos(\theta_{ij} - \phi(t)))$ under contrasting wind vectors." + "\n" +
    r"• North-East Monsoonal Wind (Left): Strengthens downwind dispersion edges from North Industrial (Manali) toward South/Coastal nodes." + "\n" +
    r"• South-West Wind (Right): Shifts directional weight coupling towards Northern downwind targets, zeroing out upwind influence."
)

fig.text(0.01, -0.06, footnote_fig3, fontsize=9, style='italic', verticalalignment='top',
         bbox=dict(boxstyle='square,pad=0.5', facecolor='#f8f9fa', edgecolor='#cccccc', alpha=1.0))

plt.tight_layout()
plt.savefig("wind_adjacency_matrix.png", dpi=300, bbox_inches='tight')
print("Plots successfully saved as spatial_nodes_map.png and wind_adjacency_matrix.png!")
