"""
弓字型 / U字型转弯路径绘图
适用条件：农机最小转弯半径 R_min ≤ W/2（即 2R_min ≤ W）
  - 2R_min = W  →  U字型（R=W/2，两段半圆）

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
几何关系（参考文献图4-9、图4-10）

θ=90°（地头边界 ⊥ 作业路径）：
  P1 = (W/2, 0)，P2 = (-W/2, 0)
  O1 = (W/2 - R, 0)，O2 = (-W/2 + R, 0)
  T1 = (W/2 - R, R)，T2 = (-W/2 + R, R)
  直行段 x = W - 2R（弓字型）或 x = 0（U字型）
  S = πR + x

θ≠90°（地头边界倾斜）：
  地头边界线方程：y = -cot(θ) * x
  P1 = (W/2, -W/2·cot θ)  驶入路径（右侧，较低）
  P2 = (-W/2, W/2·cot θ)  驶出路径（左侧，较高）

  关键几何（参考图4-10）：
  - 驶入路径（右侧）先直线前进 Δ = W·cot(θ)，到达与驶出路径等高的位置
  - 等高点 P1' = (W/2, P2.y) = (W/2, W/2·cot θ)
  - 此后与 θ=90° 情形相同，做弓字型/U字型转向
  - O1 = (W/2 - R, P2.y)，O2 = (-W/2 + R, P2.y)
  - T1 = (W/2 - R, P2.y + R)，T2 = (-W/2 + R, P2.y + R)
  - 直行段 x = W - 2R（弓字型）或 x = 0（U字型）

  直线段 Δ = P1'y - P1y = W/2·cot θ - (-W/2·cot θ) = W·cot θ

  总路径 S = Δ + πR + x = W·cot θ + πR + x
  U字型（x=0）：S = W·cot θ + πR = (π/2 + cot θ)·W  ✓（与公式4-13一致）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np
import matplotlib
matplotlib.rcParams['font.family'] = ['Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ──────────────────────────────────────────────────────────────────────────────
# 参数（可在此处修改）
# U字型要求 2*R_min = W
# ──────────────────────────────────────────────────────────────────────────────
R_min  = 1.0         # 最小转弯半径 (m)，U字型用 R=W/2=1.0
W      = 2.0         # 作业幅宽 (m)
EXTEND = 3.0         # 驶入/驶出路径延伸长度 (m)
THETA_LIST = [90, 75, 60]   # 地头边界与作业路径夹角 (°)

# ──────────────────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────────────────

def arc_points(cx, cy, r, a_start_deg, a_end_deg, ccw=True, n=200):
    a0 = np.radians(a_start_deg)
    a1 = np.radians(a_end_deg)
    if ccw:
        while a1 < a0 - 1e-9:
            a1 += 2 * np.pi
    else:
        while a1 > a0 + 1e-9:
            a1 -= 2 * np.pi
    angles = np.linspace(a0, a1, n)
    return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])


def add_arrow(ax, pts, color, every=40):
    if len(pts) < 3:
        return
    for i in range(every // 2, len(pts) - 1, every):
        ax.annotate('', xy=(pts[i+1, 0], pts[i+1, 1]),
                    xytext=(pts[i, 0], pts[i, 1]),
                    arrowprops=dict(arrowstyle='->', color=color,
                                   lw=1.6, mutation_scale=14),
                    zorder=8)


def draw_dim_arrow(ax, p1, p2, label, offset_vec, fontsize=10):
    o = np.array(offset_vec)
    q1, q2 = np.array(p1) + o, np.array(p2) + o
    ax.plot([p1[0], q1[0]], [p1[1], q1[1]], ':', color='#555', lw=1.0, zorder=3)
    ax.plot([p2[0], q2[0]], [p2[1], q2[1]], ':', color='#555', lw=1.0, zorder=3)
    ax.annotate('', xy=tuple(q2), xytext=tuple(q1),
                arrowprops=dict(arrowstyle='<->', color='#222', lw=1.3), zorder=4)
    mid = (q1 + q2) / 2
    perp = np.array([-o[1], o[0]])
    norm = np.linalg.norm(perp)
    if norm > 1e-9:
        perp = perp / norm * 0.3
    ax.text(mid[0] + perp[0], mid[1] + perp[1], label,
            ha='center', va='center', fontsize=fontsize, fontweight='bold', zorder=5)


# ──────────────────────────────────────────────────────────────────────────────
# 核心几何计算
# ──────────────────────────────────────────────────────────────────────────────

def compute_bow_u_turn(R, W, theta_deg):
    theta     = np.radians(theta_deg)
    cot_theta = np.cos(theta) / np.sin(theta) if abs(np.sin(theta)) > 1e-9 else 0.0
    is_perp   = abs(cot_theta) < 1e-9

    # ── P1、P2：驶入/驶出路径与地头边界线的交点 ──────────────────────────────
    # 地头边界线方程：y = -cot(θ) * x
    P1 = np.array([ W / 2, -W / 2 * cot_theta])   # 右侧（驶入），较低
    P2 = np.array([-W / 2,  W / 2 * cot_theta])   # 左侧（驶出），较高
    M  = np.array([0.0, 0.0])                       # 地头边界线中点

    # ── 直线段 Δ（非垂直情形，驶入路径先直行到与驶出路径等高）─────────────────
    # P1' = (W/2, P2.y)：驶入路径上与 P2 等高的点
    Delta = 0.0
    P1_prime = P1.copy()
    if not is_perp:
        Delta    = P2[1] - P1[1]          # = W * cot_theta（正值）
        P1_prime = np.array([P1[0], P2[1]])

    # ── U字型转向（以 P1' 和 P2 为起止点，等高） ──────────────────────
    # O1：P1' 正左侧 R 处
    O1 = np.array([P1_prime[0] - R, P1_prime[1]])
    # O2：P2 正右侧 R 处
    O2 = np.array([P2[0] + R, P2[1]])

    # 切点（两圆等高，公切线水平）
    T1 = np.array([O1[0], O1[1] + R])   # O1 正上方
    T2 = np.array([O2[0], O2[1] + R])   # O2 正上方

    # 直行段长度 x = T1.x - T2.x = (W/2-R) - (-W/2+R) = W - 2R
    x = T1[0] - T2[0]   #U字型 = 0

    # 弧1：O1 圆，从 P1'（O1 的 0° 方向）逆时针到 T1（O1 的 90° 方向）
    arc1 = arc_points(O1[0], O1[1], R, 0, 90, ccw=True)
    # 弧2：O2 圆，从 T2（O2 的 90° 方向）逆时针到 P2（O2 的 180° 方向）
    arc2 = arc_points(O2[0], O2[1], R, 90, 180, ccw=True)

    # 总路径长度
    S = Delta + np.pi / 2 * R + x + np.pi / 2 * R
    # = Delta + π*R + x

    # 直行段点序列
    line_seg = np.array([T1, T2]) if x > 1e-6 else None

    # ── 地头边界线（过 P1 和 P2 的直线） ─────────────────────────────────────
    bnd_half = max(3 * R, W + 1.5)
    bnd_xs   = np.array([-bnd_half, bnd_half])
    bnd_ys   = -cot_theta * bnd_xs
    boundary = np.column_stack([bnd_xs, bnd_ys])

    # ── 驶入/驶出路径 ─────────────────────────────────────────────────────────
    bottom_y = min(P1[1], P2[1]) - EXTEND
    # 驶入路径：从底部到 P1，再从 P1 直行到 P1'（Δ段）
    entry_path_lower = np.array([[P1[0], bottom_y], P1])
    entry_path_delta = np.array([P1, P1_prime]) if not is_perp else None
    # 驶出路径：从 P2 到底部
    exit_path = np.array([P2, [P2[0], bottom_y]])

    # 类型判断
    if abs(2 * R - W) < 1e-6:
        turn_type = "U字型"
    elif 2 * R < W:
        turn_type = "弓字型"
    else:
        turn_type = "参数异常（2R>W）"

    print(f'  θ={theta_deg:3d}°: Δ={Delta:.4f} m, x={x:.4f} m, S={S:.4f} m, 类型={turn_type}')

    return {
        'P1': P1, 'P2': P2, 'P1_prime': P1_prime, 'M': M,
        'O1': O1, 'O2': O2,
        'T1': T1, 'T2': T2,
        'arc1': arc1, 'arc2': arc2,
        'line_seg': line_seg,
        'boundary': boundary,
        'entry_path_lower': entry_path_lower,
        'entry_path_delta': entry_path_delta,
        'exit_path': exit_path,
        'x': x, 'Delta': Delta, 'S': S,
        'turn_type': turn_type,
        'bottom_y': bottom_y,
        'is_perp': is_perp,
        'cot_theta': cot_theta,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 绘图函数（单个子图）
# ──────────────────────────────────────────────────────────────────────────────

def plot_one(ax, g, theta_deg, R, W):
    lw = 2.8

    # 地头边界线
    ax.plot(g['boundary'][:, 0], g['boundary'][:, 1],
            'k-', linewidth=2.2, zorder=4)

    # 辅助圆（虚线）
    for center, color, ls in [
        (g['O1'], '#1a6faf', '--'),
        (g['O2'], '#c0392b', '--'),
    ]:
        circ = plt.Circle(center, R, fill=False, linestyle=ls,
                          linewidth=1.3, color=color, alpha=0.7, zorder=2)
        ax.add_patch(circ)

    # 驶入路径下段（红色，P1 以下）
    ax.plot(g['entry_path_lower'][:, 0], g['entry_path_lower'][:, 1],
            color='#e74c3c', linewidth=lw, zorder=5)
    add_arrow(ax, g['entry_path_lower'], '#e74c3c', every=1)

    # 驶入路径 Δ 段（红色，P1 → P1'，非垂直情形）
    if g['entry_path_delta'] is not None:
        ax.plot(g['entry_path_delta'][:, 0], g['entry_path_delta'][:, 1],
                color='#e74c3c', linewidth=lw, zorder=5)
        add_arrow(ax, g['entry_path_delta'], '#e74c3c', every=1)

    # 右侧弧（红色）
    ax.plot(g['arc1'][:, 0], g['arc1'][:, 1],
            color='#e74c3c', linewidth=lw, zorder=5)
    add_arrow(ax, g['arc1'], '#e74c3c', every=80)

    # 直行段（橙色，弓字型）
    if g['line_seg'] is not None and g['x'] > 1e-6:
        ax.plot(g['line_seg'][:, 0], g['line_seg'][:, 1],
                color='#e67e22', linewidth=lw, zorder=5)
        add_arrow(ax, g['line_seg'], '#e67e22', every=1)

    # 左侧弧（蓝色）
    ax.plot(g['arc2'][:, 0], g['arc2'][:, 1],
            color='#2980b9', linewidth=lw, zorder=5)
    add_arrow(ax, g['arc2'], '#2980b9', every=80)

    # 驶出路径（蓝色）
    ax.plot(g['exit_path'][:, 0], g['exit_path'][:, 1],
            color='#2980b9', linewidth=lw, zorder=5)
    add_arrow(ax, g['exit_path'], '#2980b9', every=1)

    # 关键点标注
    pts_to_label = [
        (g['P1'], '$P_1$',  0.15, -0.25),
        (g['P2'], '$P_2$', -0.40, -0.25),
        (g['M'],  '$M$',    0.12, -0.25),
        (g['T1'], '$T_1$',  0.12,  0.18),
        (g['T2'], '$T_2$', -0.40,  0.18),
    ]
    if not g['is_perp']:
        pts_to_label.append((g['P1_prime'], "$P_1'$", 0.15, -0.25))
    for pt, name, dx, dy in pts_to_label:
        ax.plot(*pt, 'ko', markersize=4.5, zorder=9)
        ax.text(pt[0] + dx, pt[1] + dy, name, fontsize=10,
                fontweight='bold', zorder=10)

    # 圆心标注
    for center, name, dx, dy in [
        (g['O1'], '$O_1$', -0.40, -0.25),
        (g['O2'], '$O_2$',  0.12, -0.25),
    ]:
        ax.plot(*center, 'o', color='#555', markersize=4.5, zorder=9)
        ax.text(center[0] + dx, center[1] + dy, name,
                fontsize=10.5, fontweight='bold', color='#333', zorder=10)

    # R_min 标注（从 O1 到圆上某点）
    r_ang = np.radians(60)
    tip = g['O1'] + R * np.array([np.cos(r_ang), np.sin(r_ang)])
    ax.annotate('', xy=tip, xytext=g['O1'],
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.3), zorder=6)
    mid_r = (g['O1'] + tip) / 2
    ax.text(mid_r[0] + 0.05, mid_r[1] + 0.1, '$R_{min}$',
            fontsize=10, color='#333', fontweight='bold')

    # Δ 标注（非垂直情形，驶入路径直行段）
    if not g['is_perp'] and g['Delta'] > 1e-6:
        draw_dim_arrow(ax,
                       g['P1'], g['P1_prime'],
                       f'$\\Delta$ = {g["Delta"]:.2f} m',
                       offset_vec=[-0.5, 0])

    # W 标注：在驶入/驶出路径底部，水平连接两条路径
    w_y = g['bottom_y'] + 0.5
    draw_dim_arrow(ax,
                   [W / 2, w_y],
                   [-W / 2, w_y],
                   f'$W$ = {W:.1f} m',
                   offset_vec=[0, -0.5])

    # x 标注（直行段，弓字型）
    if g['line_seg'] is not None and g['x'] > 1e-6:
        draw_dim_arrow(ax, g['T1'], g['T2'],
                       f'$x$ = {g["x"]:.2f} m',
                       offset_vec=[0, 0.4])

    # θ 角标注（非垂直情形）
    if theta_deg != 90:
        ax.annotate('', xy=(g['M'][0] + 0.8, g['M'][1]),
                    xytext=g['M'],
                    arrowprops=dict(arrowstyle='->', color='purple', lw=1.3))
        ax.text(g['M'][0] + 0.9, g['M'][1] + 0.15, r'$\theta$',
                fontsize=12, color='purple', fontweight='bold')

    # 公式文本框
    turn_type = g['turn_type']
    if theta_deg == 90:
        if turn_type == "U字型":
            formula_text = (f'{turn_type}\n'
                            r'$S = \pi R_{min} = \frac{\pi W}{2}$' + '\n'
                            f'  = {g["S"]:.4f} m')
        else:
            formula_text = (f'{turn_type}\n'
                            r'$x = W - 2R_{min}$' + '\n'
                            f'  = {g["x"]:.4f} m\n'
                            r'$S = \pi R_{min} + x$' + '\n'
                            f'  = {g["S"]:.3f} m')
    else:
        if turn_type == "U字型":
            formula_text = (f'{turn_type}\n'
                            r'$\Delta = W\cot\theta$' + '\n'
                            f'  = {g["Delta"]:.4f} m\n'
                            r'$S = \frac{\pi W}{2} + \Delta$' + '\n'
                            f'  = {g["S"]:.3f} m')
        else:
            formula_text = (f'{turn_type}\n'
                            r'$\Delta = W\cot\theta$' + '\n'
                            f'  = {g["Delta"]:.4f} m\n'
                            r'$x = W - 2R_{min}$' + '\n'
                            f'  = {g["x"]:.4f} m\n'
                            r'$S = \pi R_{min} + \Delta + x$' + '\n'
                            f'  = {g["S"]:.3f} m')

    ax.text(0.02, 0.02, formula_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fffde7',
                      edgecolor='#bbb', alpha=0.92), zorder=10)

    # 坐标轴设置
    all_pts = np.vstack([g['arc1'], g['arc2'],
                         g['entry_path_lower'], g['exit_path']])
    if g['entry_path_delta'] is not None:
        all_pts = np.vstack([all_pts, g['entry_path_delta']])
    if g['line_seg'] is not None:
        all_pts = np.vstack([all_pts, g['line_seg']])
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()
    pad_x = max(R * 1.5, 1.5)
    pad_y = max(R * 1.0, 1.0)
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)

    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.45, color='#aaa')
    ax.set_xlabel('横向位置 (m)', fontsize=10.5, fontweight='bold')
    ax.set_ylabel('纵向位置 (m)', fontsize=10.5, fontweight='bold')

    if theta_deg == 90:
        ax.set_title(f'{turn_type}转弯路径\n（地头边界 ⊥ 作业路径）',
                     fontsize=11, fontweight='bold', pad=8)
    else:
        ax.set_title(f'{turn_type}转弯路径\n（地头边界与作业路径夹角 θ={theta_deg}°）',
                     fontsize=11, fontweight='bold', pad=8)


# ──────────────────────────────────────────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────────────────────────────────────────

def main():
    if abs(2 * R_min - W) < 1e-9:
        main_type = 'U字型'
    elif 2 * R_min < W:
        main_type = '弓字型'
    else:
        main_type = '弓字型（注意：2R_min > W，参数异常）'

    print(f'\n{"="*60}')
    print(f'{main_type}转弯路径  R_min={R_min} m, W={W} m')
    print(f'{"="*60}')

    fig, axes = plt.subplots(1, 3, figsize=(18, 9))
    fig.patch.set_facecolor('#f0f4f8')
    fig.suptitle(
        f'{main_type}转弯路径（农机调头路径规划）\n'
        f'$R_{{min}}$ = {R_min} m，$W$ = {W} m',
        fontsize=14, fontweight='bold', y=1.01
    )

    for ax, theta_deg in zip(axes, THETA_LIST):
        g = compute_bow_u_turn(R_min, W, theta_deg)
        plot_one(ax, g, theta_deg, R_min, W)

    # 统一图例
    legend_handles = [
        mpatches.Patch(color='#e74c3c', label='驶入路径 / 右侧弧（$O_1$）'),
        mpatches.Patch(color='#e67e22', label='直行段 $x$（弓字型）'),
        mpatches.Patch(color='#2980b9', label='左侧弧（$O_2$）/ 驶出路径'),
        mpatches.Patch(color='k', label='地头边界线'),
        mpatches.Patch(edgecolor='#1a6faf', facecolor='none',
                       linestyle='--', label='辅助圆 $O_1$（$R_{min}$）'),
        mpatches.Patch(edgecolor='#c0392b', facecolor='none',
                       linestyle='--', label='辅助圆 $O_2$（$R_{min}$）'),
    ]
    axes[0].legend(handles=legend_handles, loc='upper left',
                   fontsize=9, framealpha=0.9, edgecolor='#ccc')

    plt.tight_layout(pad=1.5)
    # plt.savefig('/home/ubuntu/bow_u_turn.png', dpi=150, bbox_inches='tight')
    # print('\n图像已保存至 bow_u_turn.png')
    plt.show()

if __name__ == '__main__':
    main()
