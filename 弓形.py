"""
弓字型
适用条件：农机最小转弯半径 R_min ≤ W/2（即 2R_min ≤ W）
  - 2R_min < W  →  弓字型（两段弧 + 中间直行段，农机无需倒车）

几何关系：
  农机沿 +y 方向行驶到 P1，向左转（逆时针），
  O1 在 P1 正左侧（-x 方向）R 处：O1 = (P1.x - R, P1.y)
  弧1：从 P1（O1 的 0° 方向）逆时针到 T1（O1 的 90° 方向）
  T1 = (O1.x, O1.y + R)（O1 正上方）
  直行段：从 T1 水平向左到 T2
  T2 = (O2.x, O2.y + R)（O2 正上方）
  O2 = (P2.x + R, P2.y)（P2 正右侧 R 处）
  弧2：从 T2（O2 的 90° 方向）逆时针到 P2（O2 的 180° 方向）
  驶出路径从 P2 向下（-y）行驶

  垂直情形（θ=90°）：
    P1 = (W/2, 0), P2 = (-W/2, 0)
    O1 = (W/2 - R, 0), O2 = (-W/2 + R, 0)
    T1 = (W/2 - R, R), T2 = (-W/2 + R, R)
    x = T1.x - T2.x = W - 2R  ✓（弓字型要求 W > 2R）

  非垂直情形（θ ≠ 90°）：
    P1 和 P2 在倾斜的地头边界线上，纵向坐标不同
    O1、O2 分别在 P1、P2 的横向偏移处
    T1、T2 分别在 O1、O2 正上方
    直行段从 T1 到 T2（水平方向，因为两圆半径相同，公切线水平）
    注意：T1.y ≠ T2.y（因 P1.y ≠ P2.y），直行段不水平！
    需要用外公切线来连接两圆。

  外公切线（两圆半径相等时，外公切线平行于圆心连线）：
    O1O2 方向向量 d = O2 - O1
    法向量 n = 旋转 d 逆时针 90°（指向上方）
    T1 = O1 + R * n/|n|
    T2 = O2 + R * n/|n|
    直行段长度 x = |T1T2| = |O1O2|
"""

import numpy as np
import matplotlib
matplotlib.rcParams['font.family'] = ['Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ──────────────────────────────────────────────────────────────────────────────
# 参数（可在此处修改）
# 弓字型要求 2*R_min < W
# ──────────────────────────────────────────────────────────────────────────────
R_min = 0.8         # 最小转弯半径 (m)，需满足 2*R_min < W
W     = 2.0          # 作业幅宽 (m)
EXTEND = 3.0         # 驶入/驶出路径延伸长度 (m)
THETA_LIST = [90, 75, 60]   # 地头边界与作业路径夹角 (°)

# ──────────────────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────────────────

def arc_points(cx, cy, r, a_start_deg, a_end_deg, ccw=True, n=120):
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
    theta = np.radians(theta_deg)
    cot_theta = np.cos(theta) / np.sin(theta) if abs(np.sin(theta)) > 1e-9 else 0.0

    # 转向起点 P1（驶入路径 x=W/2 与地头边界线的交点）
    P1 = np.array([W / 2,  -W / 2 * cot_theta])
    # 转向终点 P2（驶出路径 x=-W/2 与地头边界线的交点）
    P2 = np.array([-W / 2,  W / 2 * cot_theta])
    M  = np.array([0.0, 0.0])

    # 圆心
    # O1：P1 正左侧（-x 方向）R 处
    O1 = np.array([P1[0] - R, P1[1]])
    # O2：P2 正右侧（+x 方向）R 处
    O2 = np.array([P2[0] + R, P2[1]])

    # 外公切线方向（两圆半径相等，公切线平行于圆心连线）
    d = O2 - O1
    d_len = np.linalg.norm(d)
    # 法向量（垂直于 d，指向上方）
    n = np.array([-d[1], d[0]])
    n = n / np.linalg.norm(n)
    # 确保法向量指向上方（y 分量为正）
    if n[1] < 0:
        n = -n

    # 切点
    T1 = O1 + R * n
    T2 = O2 + R * n

    # 直行段长度 = |O1O2|
    x = d_len

    # 各段弧角度
    # 弧1：O1 圆，从 P1 逆时针到 T1
    ang_P1 = np.degrees(np.arctan2(P1[1] - O1[1], P1[0] - O1[0]))
    ang_T1 = np.degrees(np.arctan2(T1[1] - O1[1], T1[0] - O1[0]))
    # 弧2：O2 圆，从 T2 逆时针到 P2
    ang_T2 = np.degrees(np.arctan2(T2[1] - O2[1], T2[0] - O2[0]))
    ang_P2 = np.degrees(np.arctan2(P2[1] - O2[1], P2[0] - O2[0]))

    arc1 = arc_points(O1[0], O1[1], R, ang_P1, ang_T1, ccw=True)
    arc2 = arc_points(O2[0], O2[1], R, ang_T2, ang_P2, ccw=True)

    # 弧度角（用于计算总路径）
    def span_ccw(a0, a1):
        a0r, a1r = np.radians(a0), np.radians(a1)
        while a1r < a0r - 1e-9:
            a1r += 2 * np.pi
        return np.degrees(a1r - a0r)

    span1 = span_ccw(ang_P1, ang_T1)
    span2 = span_ccw(ang_T2, ang_P2)

    # 总路径长度
    S = np.radians(span1) * R + x + np.radians(span2) * R

    # 直行段点序列
    line_seg = np.array([T1, T2])

    # 地头边界线：过 P1 和 P2 两点的直线（地头边界线）
    # θ=90° 时为水平线（y=0）；θ≠90° 时为斜线 y = -cot(θ) * x
    bnd_half = max(3 * R, W + 1.5)
    bnd_xs = np.array([-bnd_half, bnd_half])
    bnd_ys = -cot_theta * bnd_xs  # θ=90° 时 cot_theta=0，即水平线
    boundary = np.column_stack([bnd_xs, bnd_ys])

    # 驶入/驶出路径（延伸到图底部，两者底端对齐）
    bottom_y = min(P1[1], P2[1]) - EXTEND
    entry_path = np.array([[P1[0], bottom_y], P1])
    exit_path  = np.array([P2, [P2[0], bottom_y]])

    # 类型判断
    if abs(2 * R - W) < 1e-6:
        turn_type = "U字型"
    elif 2 * R < W:
        turn_type = "弓字型"
    else:
        turn_type = "参数异常（2R>W）"

    print(f'  θ={theta_deg:3d}°: x={x:.4f} m, S={S:.4f} m, '
          f'弧1={span1:.1f}°, 弧2={span2:.1f}°, 类型={turn_type}')

    return {
        'P1': P1, 'P2': P2, 'M': M,
        'O1': O1, 'O2': O2,
        'T1': T1, 'T2': T2,
        'arc1': arc1, 'arc2': arc2,
        'line_seg': line_seg,
        'boundary': boundary,
        'entry_path': entry_path, 'exit_path': exit_path,
        'x': x, 'S': S,
        'span1': span1, 'span2': span2,
        'turn_type': turn_type,
        'bottom_y': bottom_y,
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

    # 驶入路径（红色）
    ax.plot(g['entry_path'][:, 0], g['entry_path'][:, 1],
            color='#e74c3c', linewidth=lw, zorder=5)
    add_arrow(ax, g['entry_path'], '#e74c3c', every=1)

    # 右侧弧（红色）
    ax.plot(g['arc1'][:, 0], g['arc1'][:, 1],
            color='#e74c3c', linewidth=lw, zorder=5)
    add_arrow(ax, g['arc1'], '#e74c3c', every=50)

    # 直行段（橙色）
    if g['x'] > 1e-6:
        ax.plot(g['line_seg'][:, 0], g['line_seg'][:, 1],
                color='#e67e22', linewidth=lw, zorder=5)
        add_arrow(ax, g['line_seg'], '#e67e22', every=1)

    # 左侧弧（蓝色）
    ax.plot(g['arc2'][:, 0], g['arc2'][:, 1],
            color='#2980b9', linewidth=lw, zorder=5)
    add_arrow(ax, g['arc2'], '#2980b9', every=50)

    # 驶出路径（蓝色）
    ax.plot(g['exit_path'][:, 0], g['exit_path'][:, 1],
            color='#2980b9', linewidth=lw, zorder=5)
    add_arrow(ax, g['exit_path'], '#2980b9', every=1)

    # 关键点标注
    for pt, name, dx, dy in [
        (g['P1'], '$P_1$',  0.15, -0.25),
        (g['P2'], '$P_2$', -0.40, -0.25),
        (g['M'],  '$M$',    0.12, -0.25),
        (g['T1'], '$T_1$',  0.12,  0.18),
        (g['T2'], '$T_2$', -0.40,  0.18),
    ]:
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

    # W 标注：在驶入/驶出路径底部，水平连接两条路径
    w_y = g['bottom_y'] + 0.5   # 在路径底端稍上方
    draw_dim_arrow(ax,
                   [W / 2, w_y],   # 驶入路径（x=W/2）底部
                   [-W / 2, w_y],  # 驶出路径（x=-W/2）底部
                   f'$W$ = {W:.1f} m',
                   offset_vec=[0, -0.5])

    # x 标注（直行段）
    if g['x'] > 1e-6:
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
        x_formula = r'$x = W - 2R_{min}$'
        x_val = f'= {W - 2*R:.4f} m'
    else:
        x_formula = r'$x = \sqrt{(W-2R_{min})^2+(W\cot\theta)^2}$'
        x_val = f'= {g["x"]:.4f} m'

    formula_text = (f'{turn_type}\n'
                    + x_formula + '\n'
                    + f'  {x_val}\n'
                    + r'$S = \pi R_{min} + x$' + '\n'
                    + f'  = {g["S"]:.3f} m')
    ax.text(0.02, 0.02, formula_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fffde7',
                      edgecolor='#bbb', alpha=0.92), zorder=10)

    # 坐标轴设置
    all_pts = np.vstack([g['arc1'], g['arc2'], g['entry_path'], g['exit_path']])
    if g['x'] > 1e-6:
        all_pts = np.vstack([all_pts, g['line_seg']])
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()
    pad_x = max(R * 1.5, 1.2)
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

    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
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
