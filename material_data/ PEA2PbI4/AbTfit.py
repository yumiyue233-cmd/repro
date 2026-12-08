
# -*- coding: utf-8 -*-
"""
PEA2PbI4 (127.8 nm, 520 nm)
Absolute transmittance fitting

论文公式:
T(I) = 1 - DeltaT_NL * exp(-I / I_char) - T_ns

输入:
    I: incident peak intensity (GW/cm^2)
    T: absolute transmittance (0~1)

输出:
    1. DeltaT_NL
    2. I_char
    3. T_ns
    4. R^2, RMSE
    5. 拟合曲线图、残差图
    6. 拟合结果 CSV 和 TXT
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit
from pathlib import Path


# ============================================================
# 1. 文件路径
# ============================================================

CSV_PATH = Path("perovskite_127.8nm_520nm-I-T.csv")

OUTPUT_DIR = Path("perovskite_fit_results")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. 读取数据
# ============================================================

data = pd.read_csv(CSV_PATH)

# CSV列名为 I 和 T
I = data["I"].to_numpy(dtype=float)
T = data["T"].to_numpy(dtype=float)

# 删除无效数据
valid = np.isfinite(I) & np.isfinite(T)
I = I[valid]
T = T[valid]

# 按光强排序
sort_idx = np.argsort(I)
I = I[sort_idx]
T = T[sort_idx]

if len(I) < 4:
    raise ValueError("有效数据点过少，无法可靠拟合三个参数。")

if np.any(I < 0):
    raise ValueError("入射光强不能为负数。")

if np.any((T < 0) | (T > 1)):
    raise ValueError(
        "透射率应为0~1之间的小数。"
        "如果CSV使用百分数，请先将T列除以100。"
    )


# ============================================================
# 3. 论文中的绝对透射率模型
# ============================================================

def transmittance_model(I, delta_T_NL, I_char, T_ns):
    """
    论文公式:

    T(I) = 1 - DeltaT_NL * exp(-I/I_char) - T_ns

    Parameters
    ----------
    I : 光强，GW/cm^2
    delta_T_NL : 非线性绝对调制深度
    I_char : 特征光强，GW/cm^2
    T_ns : 非饱和损耗比例
    """

    return (
        1.0
        - delta_T_NL * np.exp(-I / I_char)
        - T_ns
    )


# ============================================================
# 4. 参数拟合
# ============================================================

# 初始参数
initial_guess = [
    0.45,   # delta_T_NL
    1.0,    # I_char
    0.39    # T_ns
]

# 参数约束
# delta_T_NL >= 0
# I_char > 0
# T_ns >= 0
lower_bounds = [0.0, 1e-8, 0.0]

# 由于 DeltaT_NL + T_ns <= 1 才能保证 T(0) >= 0，
# 这里通过拟合后检查这一物理条件。
upper_bounds = [1.0, 100.0, 1.0]

popt, pcov = curve_fit(
    transmittance_model,
    I,
    T,
    p0=initial_guess,
    bounds=(lower_bounds, upper_bounds),
    maxfev=100000
)

delta_T_NL, I_char, T_ns = popt

# 参数标准误差（协方差矩阵对角线的平方根）
param_errors = np.sqrt(np.diag(pcov))

# 拟合曲线
T_fit = transmittance_model(I, *popt)

# 检查零光强透射率
T_zero = transmittance_model(0.0, *popt)

if delta_T_NL + T_ns > 1.0:
    print("警告：拟合参数使零光强透射率小于0，请检查数据和模型。")


# ============================================================
# 5. 拟合优度评价
# ============================================================

residuals = T - T_fit

SS_res = np.sum(residuals ** 2)
SS_tot = np.sum((T - np.mean(T)) ** 2)

R_squared = 1.0 - SS_res / SS_tot

RMSE = np.sqrt(np.mean(residuals ** 2))

MAE = np.mean(np.abs(residuals))

# 95%置信区间近似值：参数值 ± 1.96 * 标准误差
confidence_95 = 1.96 * param_errors


# ============================================================
# 6. 输出拟合参数
# ============================================================

print("\n" + "=" * 55)
print("PEA2PbI4 非线性绝对透射率拟合结果")
print("=" * 55)

print(f"数据点数量       : {len(I)}")

print("\n拟合参数：")

print(
    f"Delta_T_NL       : "
    f"{delta_T_NL:.6f} ± {param_errors[0]:.6f}"
)

print(
    f"I_char           : "
    f"{I_char:.6f} ± {param_errors[1]:.6f} GW/cm^2"
)

print(
    f"T_ns             : "
    f"{T_ns:.6f} ± {param_errors[2]:.6f}"
)

print("\n透射率特征：")

print(f"T(0)             : {T_zero:.6f}")

print(f"高光强极限透射率 : {1.0 - T_ns:.6f}")

print("\n拟合评价：")

print(f"R²               : {R_squared:.8f}")
print(f"RMSE             : {RMSE:.8f}")
print(f"MAE              : {MAE:.8f}")

print("=" * 55)


# ============================================================
# 7. 绘制拟合曲线和残差
# ============================================================

I_smooth = np.linspace(0, I.max() * 1.05, 500)

T_smooth = transmittance_model(
    I_smooth,
    delta_T_NL,
    I_char,
    T_ns
)

fig, axes = plt.subplots(
    2, 1,
    figsize=(8, 8),
    gridspec_kw={"height_ratios": [3, 1]}
)

# ----------------------------
# 上图：实验数据和拟合曲线
# ----------------------------

axes[0].scatter(
    I, T,
    label="Experimental data",
    s=40
)

axes[0].plot(
    I_smooth,
    T_smooth,
    label="Fitting curve",
    linewidth=2
)

axes[0].set_xlabel("Incident peak intensity (GW/cm²)")
axes[0].set_ylabel("Absolute transmittance")

axes[0].set_title(
    "PEA2PbI4: 127.8 nm, 520 nm"
)

axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 在图中标注参数
parameter_text = (
    f"$\\Delta T_{{NL}}$ = {delta_T_NL:.4f}\n"
    f"$I_{{char}}$ = {I_char:.4f} GW/cm$^2$\n"
    f"$T_{{ns}}$ = {T_ns:.4f}\n"
    f"$R^2$ = {R_squared:.6f}"
)

axes[0].text(
    0.04, 0.96,
    parameter_text,
    transform=axes[0].transAxes,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        alpha=0.8
    )
)

# ----------------------------
# 下图：残差
# ----------------------------

axes[1].scatter(
    I,
    residuals,
    s=30
)

axes[1].axhline(
    0,
    linestyle="--",
    linewidth=1
)

axes[1].set_xlabel("Incident peak intensity (GW/cm²)")
axes[1].set_ylabel("Residual")

axes[1].grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "perovskite_fit_curve.png",
    dpi=300
)

plt.show()


# ============================================================
# 8. 保存拟合结果
# ============================================================

# 保存原始数据、拟合值和残差
result_df = pd.DataFrame({
    "I_GW_cm2": I,
    "T_experiment": T,
    "T_fitting": T_fit,
    "Residual": residuals
})

result_df.to_csv(
    OUTPUT_DIR / "fitting_data_results.csv",
    index=False
)

# 保存参数
with open(
    OUTPUT_DIR / "fitting_parameters.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("PEA2PbI4 nonlinear transmittance fitting\n")
    f.write("Thickness: 127.8 nm\n")
    f.write("Wavelength: 520 nm\n\n")

    f.write("Model:\n")
    f.write("T(I) = 1 - DeltaT_NL * exp(-I/I_char) - T_ns\n\n")

    f.write(f"Delta_T_NL = {delta_T_NL:.8f}\n")
    f.write(f"Delta_T_NL_std = {param_errors[0]:.8f}\n\n")

    f.write(f"I_char = {I_char:.8f} GW/cm^2\n")
    f.write(f"I_char_std = {param_errors[1]:.8f}\n\n")

    f.write(f"T_ns = {T_ns:.8f}\n")
    f.write(f"T_ns_std = {param_errors[2]:.8f}\n\n")

    f.write(f"T_zero = {T_zero:.8f}\n")
    f.write(f"T_infinity = {1.0 - T_ns:.8f}\n\n")

    f.write(f"R_squared = {R_squared:.8f}\n")
    f.write(f"RMSE = {RMSE:.8f}\n")
    f.write(f"MAE = {MAE:.8f}\n")

print("\n拟合完成！")
print(f"结果保存位置：{OUTPUT_DIR.resolve()}")
