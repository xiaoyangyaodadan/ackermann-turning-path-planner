"""
鱼尾形转弯路径绘制（修正版）
==============================
根据农机调头路径理论（图4-5 / 图4-6）

关键几何推导（公切线修正）：
─────────────────────────────────────────────────────────────────────────────
坐标系：
  作业路径方向：+y（向上）
  驶入路径（右侧）：x = +W/2
  驶出路径（左侧）：x = -W/2
  地头边界线：过原点，与 y 轴夹角 θ，方程 y = -cot(θ)·x

转向起点 P1 = (W/2,  -W/2·cot θ)   ← 驶入路径与边界线交点
转向终点 P2 = (-W/2, +W/2·cot θ)   ← 驶出路径与边界线交点

圆心：
  O1 = P1 + (-R_min, 0) = (W/2 - R_min,  -W/2·cot θ)
  O2 = P2 + (+R_min, 0) = (-W/2 + R_min, +W/2·cot θ)

倒车段（公切线）推导：
  两圆半径相等（均为 R_min），故外公切线与内公切线均存在。
  倒车段为两圆的【外公切线】（两圆在切线同侧）：
    - 外公切线方向 = O1→O2 方向（因两圆半径相等，外公切线平行于圆心连线）
    - 切点 T1 = O1 + R_min · n_perp   （n_perp 为 O1O2 方向的法向量，取上方）
    - 切点 T2 = O2 + R_min · n_perp
    - 倒车段长度 = |T1T2| = |O1O2|  ✓

  O1O2 方向向量：d = O2 - O1
  单位向量：     d_hat = d / |d|
  法向量（逆时针旋转 90°，取上方）：n_perp = (-d_hat[1], d_hat[0])
    （若 n_perp[1] < 0 则取反，保证切点在圆心上方）

圆弧终止角度：
  右圆弧（O1）：从 P1 方向（0°，即正右方）逆时针转到 T1 方向
    T1 相对 O1 的角度 = atan2(T1[1]-O1[1], T1[0]-O1[0])
  左圆弧（O2）：从 T2 方向逆时针转到 P2 方向（180°，即正左方）
    T2 相对 O2 的角度 = atan2(T2[1]-O2[1], T2[0]-O2[0])

验证：
  |O1O2|² = (2R_min - W)² + (W·cot θ)²  → 即公式(4-3) x = |O1O2| ✓
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc

# ── 字体 ─────────────────────────────────────────────────────────────────────
plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ═══════════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def arc_pts(center, radius, a0_deg, a1_deg, n=300):
    """逆时针圆弧点列（从 a0_deg 到 a1_deg，自动处理跨 0°）"""
    a0 = np.radians(a0_deg)
    a1 = np.radians(a1_deg)
    # 保证逆时针（a1 > a0）
    while a1 < a0:
        a1 += 2 * np.pi
    a = np.linspace(a0, a1, n)
    return center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)


def arrow_on_arc(ax, center, radius, angle_mid_deg, color, lw=1.8, da=0.18):
    """在圆弧 angle_mid_deg 处添加逆时针方向箭头"""
    am = np.radians(angle_mid_deg)
    ax.annotate('',
        xy    =(center[0] + radius * np.cos(am + da),
                center[1] + radius * np.sin(am + da)),
        xytext=(center[0] + radius * np.cos(am - da),
                center[1] + radius * np.sin(am - da)),
        arrowprops=dict(arrowstyle='->', color=color, lw=lw),
        zorder=7)


# ═══════════════════════════════════════════════════════════════════════════════
# 核心绘图函数
# ═══════════════════════════════════════════════════════════════════════════════

def draw_fishtail(ax, R_min, W, theta_deg):
    """
    在 ax 上绘制鱼尾形转弯路径。
    theta_deg : 地头边界线与作业路径（y 轴）的夹角，单位 °
    """
    theta = np.radians(theta_deg)
    is_perp = abs(theta_deg - 90) < 0.5
    cot_t = 0.0 if is_perp else np.cos(theta) / np.sin(theta)

    # ── 关键点坐标 ────────────────────────────────────────────────────────────
    P1 = np.array([ W/2,  -W/2 * cot_t])   # 转向起点（驶入路径与边界线交点）
    P2 = np.array([-W/2,  +W/2 * cot_t])   # 转向终点（驶出路径与边界线交点）

    O1 = np.array([P1[0] - R_min, P1[1]])  # 右圆弧圆心（P1 向左偏 R_min）
    O2 = np.array([P2[0] + R_min, P2[1]])  # 左圆弧圆心（P2 向右偏 R_min）

    # ── 公切线（倒车段）计算 ──────────────────────────────────────────────────
    # 两圆半径相等，外公切线平行于圆心连线 O1→O2
    d = O2 - O1                            # O1→O2 方向向量
    d_len = np.linalg.norm(d)              # = |O1O2| = x（倒车距离）
    d_hat = d / d_len                      # 单位方向向量

    # 法向量：逆时针旋转 90°
    n_perp = np.array([-d_hat[1], d_hat[0]])
    # 保证法向量指向上方（y 分量 > 0），若不是则取反
    if n_perp[1] < 0:
        n_perp = -n_perp

    # 切点
    T1 = O1 + R_min * n_perp   # 右圆弧的倒车段切点
    T2 = O2 + R_min * n_perp   # 左圆弧的倒车段切点

    x = d_len   # 倒车距离 = |O1O2| = |T1T2|
    S = np.pi * R_min + x

    # 圆弧角度（相对各自圆心）
    # 右圆弧（O1）：从 P1（角度 0°，正右方）逆时针转到 T1
    angle_P1_from_O1 = np.degrees(np.arctan2(P1[1]-O1[1], P1[0]-O1[0]))  # = 0°
    angle_T1_from_O1 = np.degrees(np.arctan2(T1[1]-O1[1], T1[0]-O1[0]))

    # 左圆弧（O2）：从 T2 逆时针转到 P2（角度 180°，正左方）
    angle_T2_from_O2 = np.degrees(np.arctan2(T2[1]-O2[1], T2[0]-O2[0]))
    angle_P2_from_O2 = np.degrees(np.arctan2(P2[1]-O2[1], P2[0]-O2[0]))  # = 180°

    # ── 地头边界线 ────────────────────────────────────────────────────────────
    bnd_half = R_min * 2.8
    if is_perp:
        bnd_xs = np.array([-bnd_half, bnd_half])
        bnd_ys = np.array([0.0, 0.0])
    else:
        bnd_xs = np.array([-bnd_half, bnd_half])
        bnd_ys = -cot_t * bnd_xs
    ax.plot(bnd_xs, bnd_ys, color='#1a1a1a', linewidth=2.5,
            zorder=4, label='地头边界线')

    # ── 辅助圆（虚线）────────────────────────────────────────────────────────
    for O in [O1, O2]:
        c = plt.Circle(O, R_min, color='#888', fill=False,
                       linestyle='--', linewidth=1.2, alpha=0.65, zorder=2)
        ax.add_patch(c)
    ax.add_patch(plt.Circle([9999, 9999], 0.01, color='#888', fill=False,
                             linestyle='--', linewidth=1.2,
                             label='辅助圆（$R_{min}$）'))

    # ── 右圆弧（O1，从 P1 逆时针到 T1，红色）────────────────────────────────
    ax1_x, ax1_y = arc_pts(O1, R_min, angle_P1_from_O1, angle_T1_from_O1)
    ax.plot(ax1_x, ax1_y, color='#d62828', linewidth=2.8, zorder=5,
            label='驶入侧转弯圆弧')
    mid_arc1 = (angle_P1_from_O1 + angle_T1_from_O1) / 2
    # 处理跨 0° 情形
    if angle_T1_from_O1 < angle_P1_from_O1:
        mid_arc1 = (angle_P1_from_O1 + angle_T1_from_O1 + 360) / 2
    arrow_on_arc(ax, O1, R_min, mid_arc1, '#d62828')

    # ── 左圆弧（O2，从 T2 逆时针到 P2，蓝色）────────────────────────────────
    ax2_x, ax2_y = arc_pts(O2, R_min, angle_T2_from_O2, angle_P2_from_O2)
    ax.plot(ax2_x, ax2_y, color='#1d6fa4', linewidth=2.8, zorder=5,
            label='驶出侧转弯圆弧')
    mid_arc2 = (angle_T2_from_O2 + angle_P2_from_O2) / 2
    if angle_P2_from_O2 < angle_T2_from_O2:
        mid_arc2 = (angle_T2_from_O2 + angle_P2_from_O2 + 360) / 2
    arrow_on_arc(ax, O2, R_min, mid_arc2, '#1d6fa4')

    # ── 倒车段（T1 → T2，橙色，与两圆相切）──────────────────────────────────
    ax.plot([T1[0], T2[0]], [T1[1], T2[1]],
            color='#e07b00', linewidth=2.5, zorder=5,
            label=f'倒车段  $x$ = {x:.2f} m')
    # 倒车方向箭头：T1 → T2
    mid_rev = (T1 + T2) / 2
    ax.annotate('',
        xy=(T2[0], T2[1]),
        xytext=(T1[0], T1[1]),
        arrowprops=dict(arrowstyle='->', color='#e07b00', lw=2.2), zorder=6)

    # 切点标记
    for T, lbl, dx, dy in [(T1, '$T_1$', 0.12, 0.18),
                            (T2, '$T_2$', -0.12, 0.18)]:
        ax.plot(*T, 's', color='#e07b00', markersize=5, zorder=8)
        ax.text(T[0]+dx, T[1]+dy, lbl, fontsize=10, ha='center',
                color='#b05000', zorder=8)

    # ── 驶入路径（右侧，x=W/2，从 P1 向下，红色，向上行驶）──────────────────
    entry_len = R_min * 1.6
    ax.plot([W/2, W/2], [P1[1] - entry_len, P1[1]],
            color='#d62828', linewidth=2.5, zorder=5, label='驶入路径')
    ax.annotate('',
        xy=(W/2, P1[1] - 0.1),
        xytext=(W/2, P1[1] - entry_len * 0.55),
        arrowprops=dict(arrowstyle='->', color='#d62828', lw=2.0), zorder=6)

    # ── 驶出路径（左侧，x=-W/2，从 P2 向下，蓝色，向下行驶）────────────────
    ax.plot([-W/2, -W/2], [P2[1], P2[1] - entry_len],
            color='#1d6fa4', linewidth=2.5, zorder=5, label='驶出路径')
    ax.annotate('',
        xy=(-W/2, P2[1] - entry_len * 0.55),
        xytext=(-W/2, P2[1] - 0.1),
        arrowprops=dict(arrowstyle='->', color='#1d6fa4', lw=2.0), zorder=6)

    # ── 转向起点/终点标记 ─────────────────────────────────────────────────────
    for P, lbl, dx, dy in [(P1, '$P_1$',  0.18, -0.28),
                            (P2, '$P_2$', -0.18, -0.28)]:
        ax.plot(*P, 'o', color='#555', markersize=5, zorder=7)
        ax.text(P[0]+dx, P[1]+dy, lbl, fontsize=11, ha='center', color='#444')

    # ── 圆心标注 ──────────────────────────────────────────────────────────────
    for O, lbl, dx, dy in [(O1, '$O_1$',  0.18, -0.28),
                            (O2, '$O_2$', -0.18, -0.28)]:
        ax.plot(*O, 'ko', markersize=5, zorder=7)
        ax.text(O[0]+dx, O[1]+dy, lbl, fontsize=13, ha='center', va='top')

    # ── 半径标注 ──────────────────────────────────────────────────────────────
    for O, ang_deg, dx_txt, dy_txt in [
            (O1, 50,   0.22, 0.05),
            (O2, 130, -0.60, 0.05)]:
        ang = np.radians(ang_deg)
        tip = (O[0] + R_min*np.cos(ang), O[1] + R_min*np.sin(ang))
        ax.annotate('', xy=tip, xytext=tuple(O),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.1,
                                    linestyle='dashed'), zorder=4)
        mid = (O[0] + R_min*np.cos(ang)*0.52 + dx_txt,
               O[1] + R_min*np.sin(ang)*0.52 + dy_txt)
        ax.text(*mid, '$R_{min}$', fontsize=11, color='#333')

    # ── 尺寸标注：W ───────────────────────────────────────────────────────────
    y_w = min(P1[1], P2[1]) - 0.55
    ax.annotate('', xy=(W/2, y_w), xytext=(-W/2, y_w),
                arrowprops=dict(arrowstyle='<->', color='#222', lw=1.5))
    ax.text(0, y_w - 0.3, f'$W$ = {W} m', ha='center', fontsize=11)

    # ── 尺寸标注：x（沿倒车段方向，偏移到切线上方）───────────────────────────
    perp_unit = n_perp  # 已是单位向量且指向上方
    offset_dist = 0.5
    dim_p1 = T1 + perp_unit * offset_dist
    dim_p2 = T2 + perp_unit * offset_dist
    ax.annotate('', xy=tuple(dim_p2), xytext=tuple(dim_p1),
                arrowprops=dict(arrowstyle='<->', color='#222', lw=1.5))
    label_pos = (T1 + T2) / 2 + perp_unit * (offset_dist + 0.25)
    ax.text(label_pos[0], label_pos[1],
            f'$x$ = {x:.2f} m', ha='center', fontsize=11)

    # ── theta 角度标注（非垂直情形）──────────────────────────────────────────
    if not is_perp:
        bnd_angle_at_P1 = 90 + theta_deg
        arc_patch = Arc(tuple(P1), 1.0, 1.0,
                        angle=0, theta1=90, theta2=bnd_angle_at_P1,
                        color='#7b2d8b', lw=1.8, zorder=6)
        ax.add_patch(arc_patch)
        mid_a = np.radians((90 + bnd_angle_at_P1) / 2)
        ax.text(P1[0] + 0.65*np.cos(mid_a),
                P1[1] + 0.65*np.sin(mid_a),
                r'$\theta$', fontsize=13, color='#7b2d8b', zorder=7)

    # ── 公式文本框 ────────────────────────────────────────────────────────────
    if is_perp:
        formula = (f"$x = 2R_{{min}} - W = {x:.2f}$ m\n"
                   f"$S = \\pi R_{{min}} + x = {S:.2f}$ m")
    else:
        formula = (f"$x = \\sqrt{{(2R_{{min}}-W)^2+(W\\cot\\theta)^2}} = {x:.2f}$ m\n"
                   f"$S = \\pi R_{{min}} + x = {S:.2f}$ m")
    ax.text(0.02, 0.02, formula,
            transform=ax.transAxes, fontsize=10.5,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fffde7',
                      edgecolor='#bbb', alpha=0.92))

    # ── 图例 ──────────────────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(color='#d62828', label='驶入路径 / 右转弯圆弧'),
        mpatches.Patch(color='#1d6fa4', label='驶出路径 / 左转弯圆弧'),
        mpatches.Patch(color='#e07b00', label=f'倒车段（公切线）$x$ = {x:.2f} m'),
        mpatches.Patch(color='#1a1a1a', label='地头边界线'),
        mpatches.Patch(facecolor='none', edgecolor='#888',
                       linestyle='--', label='辅助圆（$R_{min}$）'),
    ]
    ax.legend(handles=handles, loc='upper right',
              fontsize=9.5, framealpha=0.92, edgecolor='#ccc')

    # ── 坐标轴 ────────────────────────────────────────────────────────────────
    ax.grid(True, linestyle=':', alpha=0.35, color='#aaa')
    ax.set_aspect('equal')
    all_y = [P1[1], P2[1], T1[1], T2[1], O1[1]-R_min, O2[1]-R_min]
    y_bot = min(all_y) - entry_len * 1.1
    y_top = max(T1[1], T2[1]) + R_min * 0.9
    ax.set_xlim(-R_min*2.4, R_min*2.4)
    ax.set_ylim(y_bot, y_top)
    ax.set_xlabel('横向位置 (m)', fontsize=11)
    ax.set_ylabel('纵向位置 (m)', fontsize=11)

    title_sfx = '（地头边界⊥作业路径）' if is_perp \
        else f'（地头边界与作业路径夹角 θ={theta_deg}°）'
    ax.set_title(f'鱼尾形转弯路径 {title_sfx}',
                 fontsize=13, fontweight='bold', pad=12)

    return x, S


# ═══════════════════════════════════════════════════════════════════════════════
# 主程序：同时绘制三种情形
# ═══════════════════════════════════════════════════════════════════════════════

R_min = 5.0    # 最小转弯半径 (m)
W     = 3.0    # 作业幅宽 (m)
angles = [90, 75, 45]   # 测试多个角度

fig, axes = plt.subplots(1, 3, figsize=(24, 10))
fig.patch.set_facecolor('#ffffff')
for ax in axes:
    ax.set_facecolor('#f7f9fc')

for ax, theta_deg in zip(axes, angles):
    x, S = draw_fishtail(ax, R_min, W, theta_deg)
    print(f"theta={theta_deg:3d}°  x={x:.3f} m  S={S:.3f} m")

fig.suptitle('鱼尾形转弯路径（农机调头路径规划）',
             fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout(pad=2.5)
# plt.savefig('/home/ubuntu/fishtail_turn.png', dpi=150,
#             bbox_inches='tight', facecolor='white')
plt.show()
print("图像已保存至 fishtail_turn.png")
