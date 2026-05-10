"""
钩型转弯路径绘制（修正版，参照参考图）
====================================

钩型路径 = 梨形路径去掉左侧小弧（O1弧），大弧直接延伸到驶出路径起点 P2。
适用于 R_min ≤ W/2 的场合（此时梨形的 O2 无法存在，h 变为虚数）。

几何关系：
─────────────────────────────────────────────────────────────────────────────
坐标系：M = (0, 0)
  驶入路径：x = +W/2，农机向上（+y）
  驶出路径：x = -W/2，农机向下（-y）

  P1 = (W/2,  -W/2·cotθ)   驶入路径与地头边界线交点
  P2 = (-W/2,  W/2·cotθ)   驶出路径与地头边界线交点

  O3 = P1 + (R_min, 0) = (W/2+R_min, P1y)   P1 右侧 R_min（右侧小弧圆心）
  O1 = P2 + (-R_min, 0) = (-W/2-R_min, P2y)  P2 左侧 R_min（仅辅助圆，不参与路径）

  O2 的确定：
    O2 与 O3 外切：|O2-O3| = 2R_min
    O2 与 P2 的距离 = R_min（大弧直接到 P2，P2 在 O2 的圆上）
    O2 在 P2 右侧 R_min 处（因为驶出路径是竖直的，O2 在驶出路径右侧）：
      O2.x = P2.x + R_min = -W/2 + R_min
    
    由 |O2-O3| = 2R_min：
      (O2.x - O3.x)² + (O2.y - O3.y)² = (2R_min)²
      (-W/2+R_min - W/2-R_min)² + (O2.y - P1y)² = (2R_min)²
      (-W)² + (O2.y - P1y)² = (2R_min)²
      (O2.y - P1y)² = 4R_min² - W²
      O2.y = P1y + √(4R_min² - W²)   （取上方，O2在P1上方）
    
    条件：4R_min² ≥ W²，即 R_min ≥ W/2（钩型适用条件）

  切点 T（O2-O3 外切点）= (O2+O3)/2

  路径顺序：
    驶入（向上）→ P1
    → 右侧小弧（O3，顺时针，从 P1 的 180° 顺时针转到 T）
    → 上方大弧（O2，逆时针，从 T 逆时针转到 P2 的 270°）
    → 驶出（向下）

  P2 在 O2 上的角度：
    P2 = O2 + R_min·(cos(ang), sin(ang))
    P2.x = O2.x + R_min·cos(ang) = -W/2+R_min + R_min·cos(ang) = -W/2
    cos(ang) = -1，ang = 180°
    P2.y = O2.y + R_min·sin(180°) = O2.y（sin180°=0）
    
    但 P2.y = W/2·cotθ，O2.y = P1y + √(4R_min²-W²) = -W/2·cotθ + √(4R_min²-W²)
    P2.y = O2.y 要求：W/2·cotθ = -W/2·cotθ + √(4R_min²-W²)
    → W·cotθ = √(4R_min²-W²)
    
    这只在特定 θ 下成立，一般不满足。
    
    重新分析：O2 的 y 坐标不能简单固定，需要同时满足：
    1. |O2-O3| = 2R_min（与O3外切）
    2. |O2-P2| = R_min（P2在O2的圆上）
    
    由条件2：O2.x = P2.x + R_min·cos(φ)，O2.y = P2.y + R_min·sin(φ)
    其中 φ 是 P2→O2 的方向角。
    
    驶出路径在 P2 处的切线方向为 -y（向下），所以 O2 在 P2 的右侧（+x方向）：
    φ = 0°（O2 在 P2 正右方）
    O2 = (P2.x + R_min, P2.y) = (-W/2+R_min, P2.y)
    
    由条件1：
    (O2.x - O3.x)² + (O2.y - O3.y)² = (2R_min)²
    (-W/2+R_min - W/2-R_min)² + (P2.y - P1.y)² = (2R_min)²
    W² + (W·cotθ - (-W·cotθ))² = 4R_min²... 不对
    
    P2.y - P1.y = W/2·cotθ - (-W/2·cotθ) = W·cotθ
    
    (-W)² + (W·cotθ)² = (2R_min)²
    W²(1 + cot²θ) = 4R_min²
    W²/sin²θ = 4R_min²
    W/(2R_min) = sinθ
    
    这只在特定 θ 下成立！说明 O2 不能同时满足外切 O3 和过 P2。
    
    正确理解：大弧不一定过 P2，而是大弧的终点切线方向为 -y（向下），
    终点的 x 坐标 = -W/2（驶出路径位置）。
    
    大弧终点 E：O2 + R_min·(cos(ang_E), sin(ang_E))
    E.x = -W/2 → O2.x + R_min·cos(ang_E) = -W/2
    切线方向为 -y → 法向量方向为 -x（顺时针切线）或 +x（逆时针切线）
    大弧逆时针，切线方向 = 逆时针切线 = 法向量逆时针90°
    法向量 = (cos(ang_E), sin(ang_E))，逆时针90° = (-sin(ang_E), cos(ang_E))
    要求切线方向 = (0, -1)：
    -sin(ang_E) = 0 → ang_E = 0° 或 180°
    cos(ang_E) = -1 → ang_E = 180°
    
    所以 E = O2 + R_min·(cos180°, sin180°) = O2 + (-R_min, 0) = (O2.x-R_min, O2.y)
    E.x = O2.x - R_min = -W/2 → O2.x = -W/2 + R_min ✓
    
    E.y = O2.y（大弧终点的 y 坐标 = O2.y）
    
    但驶出路径起点 P2.y = W/2·cotθ，而 E.y = O2.y。
    
    这意味着大弧终点 E 不一定等于 P2，而是 E = (-W/2, O2.y)，
    驶出路径从 E 开始向下，不从 P2（地头边界线交点）开始。
    
    这与参考图一致：驶出路径（蓝色/深红色竖线）从大弧终点向下延伸，
    不一定从地头边界线上的点开始。
    
    所以：
    O2.x = -W/2 + R_min（由大弧终点在 x=-W/2 确定）
    O2.y 由 |O2-O3| = 2R_min 确定：
    (-W/2+R_min - W/2-R_min)² + (O2.y - P1.y)² = (2R_min)²
    W² + (O2.y - P1.y)² = 4R_min²
    O2.y = P1.y + √(4R_min² - W²)
    
    大弧终点 E = (O2.x - R_min, O2.y) = (-W/2, P1.y + √(4R_min²-W²))
    
    切点 T = (O2+O3)/2
    
    右侧小弧（O3，顺时针）：从 P1（180°）到 T
    上方大弧（O2，逆时针）：从 T 到 E（180°方向）
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc

plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def arc_pts(center, radius, a0_deg, a1_deg, direction='ccw', n=500):
    a0 = np.radians(a0_deg % 360)
    a1 = np.radians(a1_deg % 360)
    if direction == 'ccw':
        while a1 <= a0:
            a1 += 2 * np.pi
    else:
        while a1 >= a0:
            a1 -= 2 * np.pi
    t = np.linspace(a0, a1, n)
    return center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)


def add_arrow_on_arc(ax, center, radius, angle_mid_deg, direction, color, lw=2.0, da=0.07):
    am = np.radians(angle_mid_deg % 360)
    sign = 1 if direction == 'ccw' else -1
    ax.annotate('',
        xy    =(center[0]+radius*np.cos(am+sign*da), center[1]+radius*np.sin(am+sign*da)),
        xytext=(center[0]+radius*np.cos(am-sign*da), center[1]+radius*np.sin(am-sign*da)),
        arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=7)


def angle_from(center, point):
    return np.degrees(np.arctan2(point[1]-center[1], point[0]-center[0])) % 360


def draw_hook_turn(ax, R_min, W, theta_deg):
    theta = np.radians(theta_deg)
    is_perp = abs(theta_deg - 90) < 0.5
    cot_t = 0.0 if is_perp else np.cos(theta) / np.sin(theta)

    # ── 关键坐标 ──────────────────────────────────────────────────────────────
    P1 = np.array([ W/2, -W/2 * cot_t])   # 驶入路径与地头边界线交点
    P2 = np.array([-W/2,  W/2 * cot_t])   # 驶出路径与地头边界线交点（仅用于标注）

    # O3：P1 右侧 R_min（右侧小弧圆心）
    O3 = np.array([P1[0] + R_min, P1[1]])

    # O1：P2 左侧 R_min（仅辅助圆，不参与路径）
    O1 = np.array([P2[0] - R_min, P2[1]])

    # O2：大弧圆心
    # 条件：O2.x = -W/2 + R_min（大弧终点在 x=-W/2，切线方向为 -y）
    # 条件：|O2-O3| = 2R_min（与O3外切）
    O2_x = -W/2 + R_min
    val = (2*R_min)**2 - (O2_x - O3[0])**2
    if val < 0:
        print(f"  θ={theta_deg}°: 无法构造钩型路径（R_min={R_min} < W/2={W/2}）")
        return None
    O2_y = P1[1] + np.sqrt(val)
    O2 = np.array([O2_x, O2_y])

    # 切点 T（O2-O3 外切点）
    T = (O2 + O3) / 2

    # 大弧终点 E（O2 左侧 R_min，切线方向 -y）
    E = np.array([O2[0] - R_min, O2[1]])  # = (-W/2, O2.y)

    # 角度 α（O1 辅助角，参考梨形公式）
    d13 = np.linalg.norm(O3 - O1)
    alpha = np.degrees(np.arccos(np.clip(d13 / (4*R_min), -1, 1)))

    # 各弧角度
    P1_ang_O3 = angle_from(O3, P1)   # ≈ 180°
    T_ang_O3  = angle_from(O3, T)    # 顺时针终点
    T_ang_O2  = angle_from(O2, T)    # 逆时针起点
    E_ang_O2  = angle_from(O2, E)    # = 180°（逆时针终点）

    # 弧度角
    span3_cw  = (P1_ang_O3 - T_ang_O3) % 360   # 右侧小弧（顺时针）
    span2_ccw = (E_ang_O2 - T_ang_O2) % 360    # 上方大弧（逆时针）

    L3 = R_min * np.radians(span3_cw)
    L2 = R_min * np.radians(span2_ccw)
    S  = L3 + L2

    print(f"  θ={theta_deg:3d}°: α={alpha:.2f}°")
    print(f"  P1={np.round(P1,3)}, P2={np.round(P2,3)}")
    print(f"  O1={np.round(O1,3)}, O2={np.round(O2,3)}, O3={np.round(O3,3)}")
    print(f"  T={np.round(T,3)}, E={np.round(E,3)}")
    print(f"  弧3(CW):  {P1_ang_O3:.1f}°→{T_ang_O3:.1f}° (span={span3_cw:.1f}°, L={L3:.3f})")
    print(f"  弧2(CCW): {T_ang_O2:.1f}°→{E_ang_O2:.1f}° (span={span2_ccw:.1f}°, L={L2:.3f})")
    print(f"  S = {S:.4f} m")

    # ── 地头边界线 ────────────────────────────────────────────────────────────
    bnd_half = (R_min * 2 + W) * 1.5
    bnd_xs = np.array([-bnd_half, bnd_half])
    bnd_ys = (-cot_t * bnd_xs) if not is_perp else np.zeros(2)
    ax.plot(bnd_xs, bnd_ys, color='#1a1a1a', linewidth=2.5, zorder=4, label='地头边界线')

    # ── 辅助圆（虚线）────────────────────────────────────────────────────────
    # O1 辅助圆不显示
    ax.add_patch(plt.Circle(O2, R_min, color='#1d6fa4', fill=False,
                            linestyle='--', linewidth=1.3, alpha=0.65, zorder=2,
                            label='辅助圆 $O_2$'))
    ax.add_patch(plt.Circle(O3, R_min, color='#e07b00', fill=False,
                            linestyle='--', linewidth=1.3, alpha=0.65, zorder=2,
                            label='辅助圆 $O_3$'))

    # ── 右侧小弧（O3，顺时针，P1→T，红色）─────────────────────────────────
    x3, y3 = arc_pts(O3, R_min, P1_ang_O3, T_ang_O3, direction='cw')
    ax.plot(x3, y3, color='#d62828', linewidth=2.8, zorder=5,
            label='驶入路径 / 右侧小弧（$O_3$，顺时针）')
    mid3 = (P1_ang_O3 - span3_cw * 0.5) % 360
    add_arrow_on_arc(ax, O3, R_min, mid3, 'cw', '#d62828')

    # ── 上方大弧（O2，逆时针，T→E，深红色）─────────────────────────────────
    x2, y2 = arc_pts(O2, R_min, T_ang_O2, E_ang_O2, direction='ccw')
    ax.plot(x2, y2, color='#8b0000', linewidth=2.8, zorder=5,
            label='上方大弧（$O_2$，逆时针）')
    mid2 = (T_ang_O2 + span2_ccw * 0.5) % 360
    add_arrow_on_arc(ax, O2, R_min, mid2, 'ccw', '#8b0000')

    # ── 驶入路径（x=W/2，向上，红色）────────────────────────────────────────
    entry_len = R_min * 1.8
    entry_bot = P1[1] - entry_len          # 驶入路径底部 y 坐标
    ax.plot([P1[0], P1[0]], [entry_bot, P1[1]],
            color='#d62828', linewidth=2.5, zorder=5)
    ax.annotate('', xy=(P1[0], P1[1]-0.15), xytext=(P1[0], P1[1]-entry_len*0.6),
                arrowprops=dict(arrowstyle='->', color='#d62828', lw=2.0), zorder=6)

    # ── 驶出路径（x=-W/2，从E向下，蓝色，延长至与驶入路径底部对齐）────────
    exit_bot = entry_bot                   # 与驶入路径底部对齐
    ax.plot([E[0], E[0]], [E[1], exit_bot],
            color='#1d6fa4', linewidth=2.5, zorder=5)
    ax.annotate('', xy=(E[0], E[1]-(E[1]-exit_bot)*0.6),
                xytext=(E[0], E[1]-0.15),
                arrowprops=dict(arrowstyle='->', color='#1d6fa4', lw=2.0), zorder=6)

    # ── 关键点标注 ────────────────────────────────────────────────────────────
    M_pt = np.array([0.0, 0.0]) if is_perp else (P1 + P2) / 2
    for P, lbl, dx, dy in [
            (P1,   '$P_1$',  0.25, -0.45),
            (P2,   '$P_2$', -0.30, -0.45),
            (M_pt, '$M$',    0.25, -0.45),
            (T,    '$T$',    0.30,  0.20),
            (E,    '$E$',   -0.35,  0.20)]:
        ax.plot(*P, 'o', color='#333', markersize=5, zorder=8)
        ax.text(P[0]+dx, P[1]+dy, lbl, fontsize=10, ha='center', color='#333')

    # ── 圆心标注 ──────────────────────────────────────────────────────────────
    for O, lbl, dx, dy, col in [
            (O2, '$O_2$',  0.35,  0.25, '#1d6fa4'),
            (O3, '$O_3$',  0.35, -0.45, '#b05000')]:
        ax.plot(*O, 'o', color=col, markersize=5, zorder=8)
        ax.text(O[0]+dx, O[1]+dy, lbl, fontsize=13, ha='center', color=col)

    # ── R_min 标注（O2→顶部）────────────────────────────────────────────────
    top_O2 = O2 + np.array([0, R_min])
    ax.annotate('', xy=tuple(top_O2), xytext=tuple(O2),
                arrowprops=dict(arrowstyle='->', color='#1d6fa4', lw=1.2,
                                linestyle='dashed'), zorder=4)
    ax.text(O2[0]+0.25, O2[1]+R_min*0.5, '$R_{min}$', fontsize=10, color='#1d6fa4')

    # ── W 标注 ────────────────────────────────────────────────────────────────
    y_w = min(P1[1], P2[1]) - 0.6
    ax.annotate('', xy=(W/2, y_w), xytext=(-W/2, y_w),
                arrowprops=dict(arrowstyle='<->', color='#222', lw=1.5))
    ax.text(0, y_w - 0.45, f'$W={W}$ m', ha='center', fontsize=10)

    # ── α 角度标注（在 P1 处标注转弯角） ────────────────────────────────────
    ang_P1_O3 = angle_from(O3, P1)   # P1 在 O3 上的角度 ≈ 180°
    ang_T_O3  = angle_from(O3, T)    # T 在 O3 上的角度
    arc_a = Arc(tuple(P1), 1.4, 1.4, angle=0,
                theta1=90,
                theta2=90 + span3_cw,
                color='#7b2d8b', lw=1.8, zorder=6)
    ax.add_patch(arc_a)
    mid_a_deg = 90 + span3_cw / 2
    ax.text(P1[0]+0.95*np.cos(np.radians(mid_a_deg)),
            P1[1]+0.95*np.sin(np.radians(mid_a_deg)),
            r'$\alpha$', fontsize=13, color='#7b2d8b', zorder=7)

    # ── θ 角度标注（非垂直情形）──────────────────────────────────────────────
    if not is_perp:
        arc_t = Arc(tuple(P1), 1.0, 1.0, angle=0,
                    theta1=90, theta2=90+theta_deg,
                    color='#7b2d8b', lw=1.8, zorder=6)
        ax.add_patch(arc_t)
        mid_t = np.radians((90 + 90+theta_deg) / 2)
        ax.text(P1[0]+0.70*np.cos(mid_t), P1[1]+0.70*np.sin(mid_t),
                r'$\theta$', fontsize=13, color='#7b2d8b', zorder=7)

    # ── 公式文本框 ────────────────────────────────────────────────────────────
    if is_perp:
        formula = (f"$R_{{min}}={R_min}$ m,  $W={W}$ m\n"
                   f"$O_2=(-W/2+R_{{min}},\\ P_{{1y}}+\\sqrt{{4R_{{min}}^2-W^2}})$\n"
                   f"小弧（$O_3$）: 顺时针 {span3_cw:.1f}°\n"
                   f"大弧（$O_2$）: 逆时针 {span2_ccw:.1f}°\n"
                   f"$S = {S:.3f}$ m")
    else:
        formula = (f"$R_{{min}}={R_min}$ m,  $W={W}$ m,  $\\theta={theta_deg}°$\n"
                   f"小弧（$O_3$）: 顺时针 {span3_cw:.1f}°\n"
                   f"大弧（$O_2$）: 逆时针 {span2_ccw:.1f}°\n"
                   f"$S = {S:.3f}$ m")
    ax.text(0.02, 0.02, formula, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fffde7',
                      edgecolor='#bbb', alpha=0.92))

    # ── 图例 ──────────────────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(color='#d62828', label='驶入路径 / 右侧小弧（$O_3$）'),
        mpatches.Patch(color='#8b0000', label='上方大弧（$O_2$）'),
        mpatches.Patch(color='#1d6fa4', label='驶出路径'),
        mpatches.Patch(color='#1a1a1a', label='地头边界线'),
        mpatches.Patch(facecolor='none', edgecolor='#1d6fa4',
                       linestyle='--', label='辅助圆 $O_2$'),
        mpatches.Patch(facecolor='none', edgecolor='#e07b00',
                       linestyle='--', label='辅助圆 $O_3$'),
    ]
    ax.legend(handles=handles, loc='upper right', fontsize=8.5,
              framealpha=0.92, edgecolor='#ccc')

    # ── 坐标轴设置 ────────────────────────────────────────────────────────────
    ax.grid(True, linestyle=':', alpha=0.35, color='#aaa')
    ax.set_aspect('equal')
    pad = R_min * 0.7
    y_top = O2[1] + R_min + pad
    y_bot = entry_bot - pad * 0.5
    x_left  = O2[0] - R_min - pad
    x_right = O3[0] + R_min + pad
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_bot, y_top)
    ax.set_xlabel('横向位置 (m)', fontsize=11)
    ax.set_ylabel('纵向位置 (m)', fontsize=11)
    title_sfx = '（地头边界⊥作业路径）' if is_perp \
        else f'（地头边界与作业路径夹角 θ={theta_deg}°）'
    ax.set_title(f'钩型转弯路径 {title_sfx}', fontsize=12, fontweight='bold', pad=12)

    return S


# ═══════════════════════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════════════════════

R_min  = 3.0   # 最小转弯半径（需 ≥ W/2）
W      = 2.0   # 作业幅宽
angles = [90, 75, 60]

fig, axes = plt.subplots(1, 3, figsize=(24, 11))
fig.patch.set_facecolor('#ffffff')
for ax in axes:
    ax.set_facecolor('#f7f9fc')

print("=" * 70)
print(f"钩型转弯路径参数：R_min={R_min} m, W={W} m")
print(f"适用条件：R_min ≥ W/2 = {W/2} m  {'✓' if R_min >= W/2 else '✗'}")
print("=" * 70)

for ax, theta_deg in zip(axes, angles):
    draw_hook_turn(ax, R_min, W, theta_deg)

fig.suptitle(f'钩型转弯路径（梨形变种，$R_{{min}}={R_min}$ m，$W={W}$ m，两段弧，无左侧小弧）',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout(pad=2.5)
# plt.savefig('/home/ubuntu/hook_turn.png', dpi=150,
#             bbox_inches='tight', facecolor='white')
plt.show()
print("图像已保存至 hook_turn.png")
