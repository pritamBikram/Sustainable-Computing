import os
import gc
import time
import math
import psutil
import warnings
import threading
import numpy as np
import pandas as pd
from tabulate import tabulate
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from codecarbon import EmissionsTracker
except ImportError:
    os.system("pip install codecarbon -q")
    from codecarbon import EmissionsTracker

warnings.filterwarnings("ignore")

# Deterministic configuration
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WUE_L_PER_KWH = 1.8  # Standard Water Usage Effectiveness (1.8 L / kWh)

# ============================================================================
# 1. DATA PREPROCESSING & DATA LOADERS
# ============================================================================
csv_path = "/content/drive/MyDrive/Agricultural Reliability /Realiability_Dataset/Monthly price 2010-25.xlsx - Onion(MP).csv"

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    df = df.iloc[::-1].reset_index(drop=True)
    df['Modal Price (₹)'] = df['Modal Price (₹)'].fillna(df['Modal Price (₹)'].mean())
    series = df['Modal Price (₹)'].to_numpy(dtype=np.float32)
else:
    print("Warning: Target CSV not found. Generating synthetic seasonal price series.")
    n_points = 180
    series = (1500 + 400 * np.sin(np.linspace(0, 30, n_points)) + np.random.normal(0, 80, n_points)).astype(np.float32)

seq_len = 12       # 12-month lookback window
pred_len = 1       # 1-step forecast horizon
stride = pred_len

# Strict 80/20 chronological split
split_idx = int(0.8 * len(series))
train_series = series[:split_idx]

# Leak-free scaler fitting strictly on the train partition
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(train_series.reshape(-1, 1))
scaled_series = scaler.transform(series.reshape(-1, 1)).flatten()

# Universal evaluation windows
eval_windows = []
for t in range(split_idx, len(series) - pred_len + 1, stride):
    eval_windows.append({
        "ctx_raw": series[t - seq_len : t],
        "ctx_scaled": scaled_series[t - seq_len : t],
        "target_raw": series[t : t + pred_len]
    })

def build_supervised_pairs(data_arr, in_len, out_len):
    X, y = [], []
    for i in range(len(data_arr) - in_len - out_len + 1):
        X.append(data_arr[i : i + in_len])
        y.append(data_arr[i + in_len : i + in_len + out_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

train_series_scaled = scaled_series[:split_idx]
X_train_scaled, y_train_scaled = build_supervised_pairs(train_series_scaled, seq_len, pred_len)

class CommodityDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X).unsqueeze(-1)  # [B, L, 1]
        self.y = torch.tensor(y)               # [B, H]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(CommodityDataset(X_train_scaled, y_train_scaled), batch_size=32, shuffle=True)

# ============================================================================
# 2. CACHED LINEAR SSM BLOCK (MULTI-TIMESCALE DECAY)
# ============================================================================
class CachedLiteSSM(nn.Module):
    """
    Diagonal Linear SSM using cached causal convolution weights during inference.
    Multi-timescale log-decay initialization captures both spot shocks and annual cycles.
    """
    def __init__(self, d_model: int = 16, seq_len: int = 12):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len

        self.enc = nn.Linear(1, d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=2,
            groups=d_model
        )

        init_decays = torch.linspace(math.log(0.05), math.log(0.95), d_model)
        self.log_decay = nn.Parameter(init_decays)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.register_buffer("cached_weights", torch.zeros(d_model, 1, seq_len))
        self._is_cached = False

    def update_cache(self, device, dtype):
        with torch.no_grad():
            decay = -F.softplus(self.log_decay).view(self.d_model, 1, 1)
            steps = torch.arange(self.seq_len - 1, -1, -1, device=device, dtype=dtype).view(1, 1, self.seq_len)
            self.cached_weights.copy_(torch.exp(decay * steps))
            self._is_cached = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.enc(x)
        B, L, D = feat.shape
        u, gate = self.in_proj(feat).chunk(2, dim=-1)

        u_conv = F.silu(self.conv1d(u.transpose(1, 2))[:, :, :L])

        if self.training or not self._is_cached:
            decay = -F.softplus(self.log_decay).view(D, 1, 1)
            steps = torch.arange(L - 1, -1, -1, device=x.device, dtype=x.dtype).view(1, 1, L)
            weights = torch.exp(decay * steps)
        else:
            weights = self.cached_weights

        padded_u = F.pad(u_conv, (L - 1, 0))
        y_ssm = F.conv1d(padded_u, weights, groups=D).transpose(1, 2)

        y = y_ssm * F.silu(gate)
        return self.out_proj(y)

# ============================================================================
# 3. DECOMPOSED SSM FORECASTER (DIRECT TEMPORAL POOLING)
# ============================================================================
class PipelineDecompSSMForecaster(nn.Module):
    """
    Architecture:
    1. Additive Trend / Seasonal Decomposition
    2. Single-Branch Cached SSM
    3. Full Lookback Temporal Trajectory Preservation
    4. Direct Fusion Head: ŷ = f(h_trend, h_seasonal)
    """
    def __init__(self, seq_len: int = 12, pred_len: int = 1, d_model: int = 16):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model

        self.pool = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)
        self.ssm_branch = CachedLiteSSM(d_model=d_model, seq_len=seq_len)

        self.fusion = nn.Sequential(
            nn.Linear(2 * seq_len * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, pred_len)
        )

    def prepare_inference(self):
        """Precomputes weights and caches them directly into GPU SRAM/VRAM"""
        self.eval()
        p = next(self.parameters())
        self.ssm_branch.update_cache(device=p.device, dtype=p.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape

        # Step 1: Decomposition (Low / High)
        x_t = x.transpose(1, 2)
        trend = self.pool(x_t).transpose(1, 2)
        seasonal = x - trend

        # Step 2: Single-branch batch-parallel execution
        stacked_input = torch.cat([trend, seasonal], dim=0)  # [2*B, L, 1]
        stacked_features = self.ssm_branch(stacked_input)     # [2*B, L, D]

        # Step 3: Full Temporal Pooling
        h_trend = stacked_features[:B].reshape(B, -1)        # [B, L * D]
        h_seasonal = stacked_features[B:].reshape(B, -1)     # [B, L * D]

        # Step 4: Direct forecast prediction
        return self.fusion(torch.cat([h_trend, h_seasonal], dim=-1))

# ============================================================================
# 4. SYSTEM RESOURCE MONITOR & TRAINING
# ============================================================================
class RAMMonitor:
    def __init__(self, interval=0.01):
        self.process = psutil.Process(os.getpid())
        self.interval = interval
        self.baseline_mb = 0.0
        self.peak_mb = 0.0
        self.running = False
        self.thread = None

    def _monitor(self):
        while self.running:
            try:
                current_mb = self.process.memory_info().rss / (1024 ** 2)
                self.peak_mb = max(self.peak_mb, current_mb)
            except psutil.Error:
                pass
            time.sleep(self.interval)

    def start(self):
        self.baseline_mb = self.process.memory_info().rss / (1024 ** 2)
        self.peak_mb = self.baseline_mb
        self.running = True
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join()
        final_mb = self.process.memory_info().rss / (1024 ** 2)
        self.peak_mb = max(self.peak_mb, final_mb)
        return {
            "baseline_ram_mb": self.baseline_mb,
            "peak_ram_mb": self.peak_mb,
            "incremental_peak_ram_mb": max(0.0, self.peak_mb - self.baseline_mb)
        }

model = PipelineDecompSSMForecaster(seq_len=seq_len, pred_len=pred_len, d_model=16).to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

criterion = nn.SmoothL1Loss(beta=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-3)
num_epochs = 40
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-4)

if torch.cuda.is_available():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
gc.collect()

train_ram_monitor = RAMMonitor(interval=0.01)
train_ram_monitor.start()

train_tracker = EmissionsTracker(
    project_name="Train-HighPerf-SSM",
    measure_power_secs=1,
    save_to_file=False,
    log_level="error"
)
train_tracker.start()
t_train_start = time.perf_counter()

model.train()
for epoch in range(num_epochs):
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(bx)
        loss = criterion(out, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
    scheduler.step()

if torch.cuda.is_available():
    torch.cuda.synchronize()

train_time_s = time.perf_counter() - t_train_start
train_emissions_kg = train_tracker.stop()
train_ram_metrics = train_ram_monitor.stop()

train_energy_wh = (
    train_tracker._total_energy.kWh if hasattr(train_tracker, "_total_energy") else 0.0
) * 1000.0
if train_energy_wh == 0.0:
    train_energy_wh = train_time_s * 70.0 / 3600.0

# ============================================================================
# 5. HARDWARE INFERENCE & ACCURACY BENCHMARK
# ============================================================================
model.eval()
model.prepare_inference()

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

all_inps_np = np.stack([w["ctx_scaled"] for w in eval_windows])
all_inps_tensor = torch.tensor(all_inps_np, dtype=torch.float32).unsqueeze(-1).to(device)

# Warm-up pass (excluded from inference energy and latency)
with torch.no_grad():
    for _ in range(10):
        _ = model(all_inps_tensor)

if torch.cuda.is_available():
    torch.cuda.synchronize()

del _
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

infer_ram_monitor = RAMMonitor(interval=0.01)
infer_ram_monitor.start()

test_tracker = EmissionsTracker(
    project_name="Test-HighPerf-SSM",
    measure_power_secs=1,
    save_to_file=False,
    log_level="error"
)
test_tracker.start()

if torch.cuda.is_available():
    torch.cuda.synchronize()
t_eval_start = time.perf_counter()

with torch.no_grad():
    all_preds_tensor = model(all_inps_tensor)

if torch.cuda.is_available():
    torch.cuda.synchronize()
total_eval_latency_s = time.perf_counter() - t_eval_start

test_emissions_kg = test_tracker.stop()
infer_ram_metrics = infer_ram_monitor.stop()

infer_ram_baseline = infer_ram_metrics["baseline_ram_mb"]
infer_ram_peak = infer_ram_metrics["peak_ram_mb"]
infer_ram_incremental = infer_ram_metrics["incremental_peak_ram_mb"]

if torch.cuda.is_available():
    torch.cuda.synchronize()
    infer_gpu_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    infer_gpu_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
else:
    infer_gpu_peak_mb = 0.0
    infer_gpu_reserved_mb = 0.0

all_preds_scaled = all_preds_tensor.cpu().numpy().reshape(-1, 1)
all_preds_raw = scaler.inverse_transform(all_preds_scaled).flatten()
all_targets_raw = np.array([w["target_raw"][0] for w in eval_windows], dtype=np.float64)

test_energy_kwh = test_tracker._total_energy.kWh if hasattr(test_tracker, "_total_energy") else 0.0
test_energy_mwh = test_energy_kwh * 1e6
num_windows = len(eval_windows)

avg_latency_ms = (total_eval_latency_s / max(num_windows, 1)) * 1000.0
energy_per_win_mwh = test_energy_mwh / max(num_windows, 1)
carbon_gco2e = (test_emissions_kg * 1000.0) if test_emissions_kg else 0.0
water_ml = test_energy_kwh * WUE_L_PER_KWH * 1000.0

rmse = math.sqrt(mean_squared_error(all_targets_raw, all_preds_raw))
mae = mean_absolute_error(all_targets_raw, all_preds_raw)
mape = np.mean(np.abs((all_targets_raw - all_preds_raw) / np.clip(all_targets_raw, 1e-5, None))) * 100.0

# ============================================================================
# 6. CONSOLIDATED EMPIRICAL METRICS AUDIT
# ============================================================================
bench_df = pd.DataFrame([{
    "Model": "High-Perf Cached-SSM (Direct Pooling)",
    "Category": "Proposed Green SSM",
    "Params": f"{total_params:,}",
    "Baseline RAM (MB)": round(infer_ram_baseline, 2),
    "Peak RAM (MB)": round(infer_ram_peak, 2),
    "Incremental Peak RAM (MB)": round(infer_ram_incremental, 2),
    "Peak GPU Allocated (MB)": round(infer_gpu_peak_mb, 2),
    "Peak GPU Reserved (MB)": round(infer_gpu_reserved_mb, 2),
    "Train Time (s)": round(train_time_s, 2),
    "Train Energy (Wh)": round(train_energy_wh, 4),
    "Test Energy (mWh)": round(test_energy_mwh, 4),
    "Energy/Window (mWh)": round(energy_per_win_mwh, 6),
    "Carbon (g CO2e)": round(carbon_gco2e, 4),
    "Water (mL)": round(water_ml, 6),
    "Avg Latency (ms)": round(avg_latency_ms, 4),
    "RMSE (₹)": round(rmse, 2),
    "MAE (₹)": round(mae, 2),
    "MAPE (%)": round(mape, 2)
}])

bench_df.to_csv("bench_df.csv", index=False)

print("\n" + "=" * 160)
print("       HIGH-PERFORMANCE GREEN SSM BENCHMARK AUDIT (ACCURACY, MEMORY & ENERGY)")
print("=" * 160)
print(tabulate(bench_df, headers="keys", tablefmt="fancy_grid", showindex=False))
