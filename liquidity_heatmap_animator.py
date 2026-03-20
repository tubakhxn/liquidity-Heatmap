import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from mpl_toolkits.mplot3d import Axes3D

# --- Data Generation ---
def generate_synthetic_liquidity_data(num_time_steps=300, num_price_levels=60, seed=42):
    np.random.seed(seed)
    base_liquidity = np.random.normal(loc=50, scale=10, size=(num_time_steps, num_price_levels))
    # Add flowing effect
    for t in range(1, num_time_steps):
        base_liquidity[t] += 0.8 * base_liquidity[t-1] + np.random.normal(0, 5, num_price_levels)
    # Add random whale spikes
    for _ in range(num_time_steps // 10):
        t = np.random.randint(0, num_time_steps)
        p = np.random.randint(0, num_price_levels)
        base_liquidity[t, max(0, p-1):min(num_price_levels, p+2)] += np.random.uniform(100, 300)
    # Ensure no negative liquidity
    base_liquidity = np.clip(base_liquidity, 0, None)
    return base_liquidity

# --- Custom Colormap ---
def get_liquidity_colormap():
    colors = [(0, '#0a1a4f'), (0.4, '#5a189a'), (0.7, '#f72585'), (1, '#ffe066')]
    return LinearSegmentedColormap.from_list('liquidity', [c[1] for c in colors], N=256)

# --- Heatmap Animation ---

def animate_liquidity_cube(data, window_size=40, interval=60, blur_sigma=1.2):
    num_time_steps, num_price_levels = data.shape
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')

    cmap = get_liquidity_colormap()
    vmin, vmax = np.percentile(data, 5), np.percentile(data, 99)

    # Prepare grid
    X = np.arange(window_size)
    Y = np.arange(num_price_levels)
    X, Y = np.meshgrid(X, Y)

    def get_window(t):
        start = max(0, t - window_size)
        end = t
        window = data[start:end]
        # Transpose so y=price, x=time
        return window.T

    # Initial frame
    Z = gaussian_filter(get_window(window_size), sigma=blur_sigma)
    surf = [ax.plot_surface(X, Y, Z, cmap=cmap, vmin=vmin, vmax=vmax, rstride=1, cstride=1, linewidth=0, antialiased=True, alpha=0.97)]

    # Cube effect: set limits and grid
    ax.set_xlim(0, window_size-1)
    ax.set_ylim(0, num_price_levels-1)
    ax.set_zlim(vmin, vmax)
    ax.grid(True, color='white', alpha=0.2)
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')
    ax.xaxis.pane.set_facecolor((0,0,0,0.0))
    ax.yaxis.pane.set_facecolor((0,0,0,0.0))
    ax.zaxis.pane.set_facecolor((0,0,0,0.0))
    ax.set_xlabel('Time', color='white', fontsize=13)
    ax.set_ylabel('Price Level', color='white', fontsize=13)
    ax.set_zlabel('Liquidity', color='white', fontsize=13)
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.tick_params(axis='z', colors='white')
    ax.set_title('Liquidity Cube (Flowing Market)', color='white', fontsize=16, pad=15)

    # Colorbar (custom for 3D)
    mappable = plt.cm.ScalarMappable(cmap=cmap)
    mappable.set_array(data)
    cbar = fig.colorbar(mappable, ax=ax, pad=0.1, aspect=30, shrink=0.7)
    cbar.set_label('Liquidity Intensity', color='white', fontsize=12)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    cbar.outline.set_edgecolor('white')
    cbar.ax.set_facecolor('black')

    def update(frame):
        Z = gaussian_filter(get_window(frame), sigma=blur_sigma)
        ax.cla()
        # Re-apply cube/grid/labels for each frame
        ax.set_xlim(0, window_size-1)
        ax.set_ylim(0, num_price_levels-1)
        ax.set_zlim(vmin, vmax)
        ax.grid(True, color='white', alpha=0.2)
        ax.xaxis.pane.set_edgecolor('w')
        ax.yaxis.pane.set_edgecolor('w')
        ax.zaxis.pane.set_edgecolor('w')
        ax.xaxis.pane.set_facecolor((0,0,0,0.0))
        ax.yaxis.pane.set_facecolor((0,0,0,0.0))
        ax.zaxis.pane.set_facecolor((0,0,0,0.0))
        ax.set_xlabel('Time', color='white', fontsize=13)
        ax.set_ylabel('Price Level', color='white', fontsize=13)
        ax.set_zlabel('Liquidity', color='white', fontsize=13)
        ax.tick_params(axis='x', colors='white')
        ax.tick_params(axis='y', colors='white')
        ax.tick_params(axis='z', colors='white')
        ax.set_title('Liquidity Cube (Flowing Market)', color='white', fontsize=16, pad=15)
        surf[0] = ax.plot_surface(X, Y, Z, cmap=cmap, vmin=vmin, vmax=vmax, rstride=1, cstride=1, linewidth=0, antialiased=True, alpha=0.97)
        return surf

    ani = animation.FuncAnimation(fig, update, frames=range(window_size, num_time_steps),
                                  interval=interval, blit=False, repeat=True)
    plt.tight_layout()
    plt.show()

# --- Main Entrypoint ---

def main():
    data = generate_synthetic_liquidity_data(num_time_steps=400, num_price_levels=70)
    animate_liquidity_cube(data, window_size=50, interval=50, blur_sigma=1.5)

if __name__ == '__main__':
    main()
