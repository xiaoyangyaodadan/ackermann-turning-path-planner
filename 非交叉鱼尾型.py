"""
无交叉鱼尾形转弯路径（梨形变种）
====================================

梨形路径中 O2 圆心在上方，但只取 O2 的下方劣弧（靠近地头边界线的短弧，
即 T13 → T12 之间的劣弧），形成无交叉的鱼尾形路径。

路径顺序：
  驶入(向下) → P1
  → 右侧小弧 O3（逆时针，P1 → T13，劣弧，在地头边界线上方）
  → O2 上方劣弧（顺时针，T13 → T12，劣弧，在地头边界线上方）
  → 左侧小弧 O1（逆时针，T12 → P2，劣弧，在地头边界线上方）
  → 驶出(向下)

几何关系：
  O3 = P1 + (R_min, 0)         P1 右侧 R_min
  O1 = P2 + (-R_min, 0)        P2 左侧 R_min
  O2 = 垂直平分线上方，|O2-O1|=|O2-O3|=2R_min  （梨形大弧圆心）
  T13 = (O2 + O3) / 2          O2-O3 外切点
  T12 = (O2 + O1) / 2          O2-O1 外切点
  
  O2 的劣弧：从 T13 顺时针到 T12（取靠近地头边界线的短弧）
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc

plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def angle_from(center, point):
    """返回从 center 到 point 的角度（度，0-360）"""
    return np.degrees(np.arctan2(point[1]-center[1], point[0]-center[0])) % 360


def arc_pts(center, radius, a_start_deg, a_end_deg, direction='ccw', n=500):
    """生成弧线点集，direction='ccw'逆时针，'cw'顺时针"""
    a0 = np.radians(a_start_deg % 360)
    a1 = np.radians(a_end_deg % 360)
    if direction == 'ccw':
        while a1 <= a0:
            a1 += 2*np.pi
        # 确保是劣弧（<= 180°）
        if a1 - a0 > np.pi + 1e-6:
            a1 -= 2*np.pi
    else:
        while a1 >= a0:
            a1 -= 2*np.pi
        # 确保是劣弧（<= 180°）
        if a0 - a1 > np.pi + 1e-6:
            a1 += 2*np.pi
    t = np.linspace(a0, a1, n)
    return center[0] + radius*np.cos(t), center[1] + radius*np.sin(t)


def arc_span(a_start_deg, a_end_deg, direction='ccw'):
    """计算弧的角度跨度（度）"""
    a0 = a_start_deg % 360
    a1 = a_end_deg % 360
    if direction == 'ccw':
        span = (a1 - a0) % 360
    else:
        span = (a0 - a1) % 360
    return span


def add_arrow(ax, center, radius, angle_mid_deg, direction, color, lw=2.0, da=0.07):
    am = np.radians(angle_mid_deg % 360)
    sign = 1 if direction == 'ccw' else -1
    ax.annotate('',
        xy    =(center[0]+radius*np.cos(am+sign*da), center[1]+radius*np.sin(am+sign*da)),
        xytext=(center[0]+radius*np.cos(am-sign*da), center[1]+radius*np.sin(am-sign*da)),
        arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=7)


def draw_no_cross_fishtail(ax, R_min, W, theta_deg):
    theta = np.radians(theta_deg)
    is_perp = abs(theta_deg - 90) < 0.5
    cot_t = 0.0 if is_perp else np.cos(theta)/np.sin(theta)

    # ── 关键坐标 ──────────────────────────────────────────────────────────────
    # P1: 驶入路径与地头边界线交点（右侧）
    # P2: 驶出路径与地头边界线交点（左侧）
    P1 = np.array([ W/2, -W/2*cot_t])
    P2 = np.array([-W/2,  W/2*cot_t])

    # O3: P1 右侧 R_min（右侧小弧圆心）
    # O1: P2 左侧 R_min（左侧小弧圆心）
    O3 = np.array([P1[0]+R_min, P1[1]])
    O1 = np.array([P2[0]-R_min, P2[1]])

    # O2: O1O3 垂直平分线上方，|O2-O1|=|O2-O3|=2R_min（梨形大弧圆心）
    d13 = np.linalg.norm(O3-O1)
    O2_mid = (O1+O3)/2
    h_sq = max((2*R_min)**2 - (d13/2)**2, 0)
    d_vec = (O3-O1)/d13
    perp = np.array([-d_vec[1], d_vec[0]])
    if perp[1] < 0:
        perp = -perp  # 确保 perp 指向上方

    O2 = O2_mid + np.sqrt(h_sq)*perp   # 梨形大弧圆心（上方）

    # T13: O2-O3 外切点（在 O2 和 O3 连线中点）
    # T12: O2-O1 外切点（在 O2 和 O1 连线中点）
    T13 = (O2 + O3) / 2
    T12 = (O2 + O1) / 2

    # ── 各弧角度计算 ──────────────────────────────────────────────────────────
    # 弧1：O3 逆时针，P1 → T13
    # P1 在 O3 的 180° 方向（O3 = P1 + (R_min,0)，所以 P1 在 O3 左侧）
    P1a_O3  = angle_from(O3, P1)   # 应约为 180°
    T13a_O3 = angle_from(O3, T13)
    span3 = arc_span(P1a_O3, T13a_O3, 'ccw')
    # 取劣弧（< 180°），如果逆时针超过 180°，改为顺时针
    if span3 > 180:
        span3 = 360 - span3
        dir3 = 'cw'
    else:
        dir3 = 'ccw'

    # 弧2：O2 顺时针，T13 → T12（取劣弧，靠近地头边界线的短弧）
    T13a_O2 = angle_from(O2, T13)
    T12a_O2 = angle_from(O2, T12)
    span2_cw  = arc_span(T13a_O2, T12a_O2, 'cw')
    span2_ccw = arc_span(T13a_O2, T12a_O2, 'ccw')
    # 取劣弧（较小的那个）
    if span2_cw <= span2_ccw:
        span2 = span2_cw
        dir2 = 'cw'
    else:
        span2 = span2_ccw
        dir2 = 'ccw'

    # 弧3：O1 逆时针，T12 → P2
    # P2 在 O1 的 0° 方向（O1 = P2 + (-R_min,0)，所以 P2 在 O1 右侧）
    T12a_O1 = angle_from(O1, T12)
    P2a_O1  = angle_from(O1, P2)   # 应约为 0°
    span1 = arc_span(T12a_O1, P2a_O1, 'ccw')
    if span1 > 180:
        span1 = 360 - span1
        dir1 = 'cw'
    else:
        dir1 = 'ccw'

    L3 = R_min * np.radians(span3)
    L2 = R_min * np.radians(span2)
    L1 = R_min * np.radians(span1)
    S  = L3 + L2 + L1

    alpha = np.degrees(np.arccos(np.clip(d13/(4*R_min), -1, 1)))

    print(f"  θ={theta_deg:3d}°: α={alpha:.2f}°, |O1O3|={d13:.3f} m")
    print(f"  O2={np.round(O2,3)}, T13={np.round(T13,3)}, T12={np.round(T12,3)}")
    print(f"  弧O3({dir3.upper()})={span3:.1f}°, 弧O2({dir2.upper()})={span2:.1f}°, 弧O1({dir1.upper()})={span1:.1f}°")
    print(f"  S = {L3:.3f}+{L2:.3f}+{L1:.3f} = {S:.4f} m")

    # ── 地头边界线 ────────────────────────────────────────────────────────────
    bnd_half = (R_min*2+W)*1.5
    bnd_xs = np.array([-bnd_half, bnd_half])
    bnd_ys = (-cot_t*bnd_xs) if not is_perp else np.zeros(2)
    ax.plot(bnd_xs, bnd_ys, color='#1a1a1a', linewidth=2.5, zorder=4)

    # ── 辅助圆（虚线）────────────────────────────────────────────────────────
    ax.add_patch(plt.Circle(O1, R_min, color='#888888', fill=False,
                            linestyle='--', linewidth=1.3, alpha=0.65, zorder=2))
    ax.add_patch(plt.Circle(O2, R_min, color='#555555', fill=False,
                            linestyle='--', linewidth=1.3, alpha=0.45, zorder=2))
    ax.add_patch(plt.Circle(O3, R_min, color='#e07b00', fill=False,
                            linestyle='--', linewidth=1.3, alpha=0.65, zorder=2))

    # ── 右侧小弧 O3（P1 → T13，红色）────────────────────────────────────────
    x3, y3 = arc_pts(O3, R_min, P1a_O3, T13a_O3, direction=dir3)
    ax.plot(x3, y3, color='#d62828', linewidth=2.8, zorder=5)
    if dir3 == 'ccw':
        mid3 = (P1a_O3 + span3*0.5) % 360
    else:
        mid3 = (P1a_O3 - span3*0.5) % 360
    add_arrow(ax, O3, R_min, mid3, dir3, '#d62828')

    # ── O2 劣弧（T13 → T12，深蓝色）─────────────────────────────────────────
    x2, y2 = arc_pts(O2, R_min, T13a_O2, T12a_O2, direction=dir2)
    ax.plot(x2, y2, color='#1d3a8b', linewidth=2.8, zorder=5)
    if dir2 == 'cw':
        mid2 = (T13a_O2 - span2*0.5) % 360
    else:
        mid2 = (T13a_O2 + span2*0.5) % 360
    add_arrow(ax, O2, R_min, mid2, dir2, '#1d3a8b')

    # ── 左侧小弧 O1（T12 → P2，深红色）──────────────────────────────────────
    x1, y1 = arc_pts(O1, R_min, T12a_O1, P2a_O1, direction=dir1)
    ax.plot(x1, y1, color='#8b0000', linewidth=2.8, zorder=5)
    if dir1 == 'ccw':
        mid1 = (T12a_O1 + span1*0.5) % 360
    else:
        mid1 = (T12a_O1 - span1*0.5) % 360
    add_arrow(ax, O1, R_min, mid1, dir1, '#8b0000')

    # ── 驶入路径（红色，向上进入 P1）─────────────────────────────────────────
    entry_len = R_min * 1.8
    entry_bot = P1[1] - entry_len
    ax.plot([P1[0], P1[0]], [entry_bot, P1[1]], color='#d62828', linewidth=2.5, zorder=5)
    ax.annotate('', xy=(P1[0], P1[1]-0.15), xytext=(P1[0], P1[1]-entry_len*0.6),
                arrowprops=dict(arrowstyle='->', color='#d62828', lw=2.0), zorder=6)

    # ── 驶出路径（深红色，向下，与驶入路径底部对齐）─────────────────────────
    exit_bot = entry_bot
    ax.plot([P2[0], P2[0]], [P2[1], exit_bot], color='#8b0000', linewidth=2.5, zorder=5)
    ax.annotate('', xy=(P2[0], P2[1]-(P2[1]-exit_bot)*0.6),
                xytext=(P2[0], P2[1]-0.15),
                arrowprops=dict(arrowstyle='->', color='#8b0000', lw=2.0), zorder=6)

    # ── 关键点标注 ────────────────────────────────────────────────────────────
    M_pt = (P1+P2)/2
    for pt, lbl, dx, dy in [
            (P1,    '$P_1$',    0.30, -0.50),
            (P2,    '$P_2$',   -0.30, -0.50),
            (M_pt,  '$M$',      0.25, -0.50),
            (T13,   '$T_{13}$', 0.50,  0.30),
            (T12,   '$T_{12}$',-0.50,  0.30)]:
        ax.plot(*pt, 'o', color='#333', markersize=5, zorder=8)
        ax.text(pt[0]+dx, pt[1]+dy, lbl, fontsize=9, ha='center', color='#333')

    # ── 圆心标注 ──────────────────────────────────────────────────────────────
    for O, lbl, dx, dy, col in [
            (O1, '$O_1$',  -0.50, -0.50, '#555'),
            (O2, '$O_2$',   0.00,  0.50, '#333'),
            (O3, '$O_3$',   0.50, -0.50, '#b05000')]:
        ax.plot(*O, 'o', color=col, markersize=5, zorder=8)
        ax.text(O[0]+dx, O[1]+dy, lbl, fontsize=11, ha='center', color=col)

    # ── R_min 标注 ────────────────────────────────────────────────────────────
    top_O3 = O3 + np.array([0, R_min])
    ax.annotate('', xy=tuple(top_O3), xytext=tuple(O3),
                arrowprops=dict(arrowstyle='->', color='#b05000', lw=1.2,
                                linestyle='dashed'), zorder=4)
    ax.text(O3[0]+0.35, O3[1]+R_min*0.5, '$R_{min}$', fontsize=10, color='#b05000')

    # ── W 标注 ────────────────────────────────────────────────────────────────
    y_w = min(P1[1], P2[1]) - 0.6
    ax.annotate('', xy=(W/2, y_w), xytext=(-W/2, y_w),
                arrowprops=dict(arrowstyle='<->', color='#222', lw=1.5))
    ax.text(0, y_w-0.45, f'$W={W}$ m', ha='center', fontsize=10)

    # ── α 角度标注（O1处）───────────────────────────────────────────────────
    a1_ang = T12a_O1
    a2_ang = P2a_O1
    # 确保标注劣弧
    if arc_span(a1_ang, a2_ang, 'ccw') > 180:
        a1_ang, a2_ang = a2_ang, a1_ang
    arc_a = Arc(tuple(O1), 1.6, 1.6, angle=0,
                theta1=min(a1_ang, a2_ang), theta2=max(a1_ang, a2_ang),
                color='#7b2d8b', lw=1.8, zorder=6)
    ax.add_patch(arc_a)
    mid_a = (a1_ang + a2_ang) / 2
    ax.text(O1[0]+1.1*np.cos(np.radians(mid_a)),
            O1[1]+1.1*np.sin(np.radians(mid_a)),
            r'$\alpha$', fontsize=13, color='#7b2d8b', zorder=7)

    # ── β 角度标注（O3处）───────────────────────────────────────────────────
    b1_ang = P1a_O3
    b2_ang = T13a_O3
    arc_b = Arc(tuple(O3), 1.6, 1.6, angle=0,
                theta1=min(b1_ang, b2_ang), theta2=max(b1_ang, b2_ang),
                color='#1a7a1a', lw=1.8, zorder=6)
    ax.add_patch(arc_b)
    mid_b = (b1_ang + b2_ang) / 2
    ax.text(O3[0]+1.1*np.cos(np.radians(mid_b)),
            O3[1]+1.1*np.sin(np.radians(mid_b)),
            r'$\beta$', fontsize=13, color='#1a7a1a', zorder=7)

    # ── θ 角度标注（非垂直情形）──────────────────────────────────────────────
    if not is_perp:
        arc_t = Arc(tuple(P1), 1.0, 1.0, angle=0,
                    theta1=90, theta2=90+theta_deg,
                    color='#7b2d8b', lw=1.8, zorder=6)
        ax.add_patch(arc_t)
        mid_t = np.radians((90+90+theta_deg)/2)
        ax.text(P1[0]+0.70*np.cos(mid_t), P1[1]+0.70*np.sin(mid_t),
                r'$\theta$', fontsize=13, color='#7b2d8b', zorder=7)

    # ── 公式文本框 ────────────────────────────────────────────────────────────
    if is_perp:
        formula = (f"$R_{{min}}={R_min}$ m,  $W={W}$ m\n"
                   f"$\\alpha=\\beta={alpha:.1f}°$\n"
                   f"弧$O_3$({dir3.upper()}): {span3:.1f}°,  弧$O_2$({dir2.upper()}): {span2:.1f}°\n"
                   f"弧$O_1$({dir1.upper()}): {span1:.1f}°\n"
                   f"$S = {S:.3f}$ m")
    else:
        formula = (f"$R_{{min}}={R_min}$ m,  $W={W}$ m,  $\\theta={theta_deg}°$\n"
                   f"$|O_1O_3|={d13:.3f}$ m,  $\\alpha={alpha:.1f}°$\n"
                   f"弧$O_3$({dir3.upper()}): {span3:.1f}°,  弧$O_2$({dir2.upper()}): {span2:.1f}°\n"
                   f"弧$O_1$({dir1.upper()}): {span1:.1f}°\n"
                   f"$S = {S:.3f}$ m")
    ax.text(0.02, 0.02, formula, transform=ax.transAxes, fontsize=9.0,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fffde7',
                      edgecolor='#bbb', alpha=0.92))

    # ── 图例 ──────────────────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(color='#d62828', label='驶入路径 / 右侧小弧（$O_3$）'),
        mpatches.Patch(color='#1d3a8b', label='$O_2$ 劣弧（连接弧）'),
        mpatches.Patch(color='#8b0000', label='左侧小弧（$O_1$）/ 驶出路径'),
        mpatches.Patch(color='#1a1a1a', label='地头边界线'),
        mpatches.Patch(facecolor='none', edgecolor='#888',
                       linestyle='--', label='辅助圆 $O_1$'),
        mpatches.Patch(facecolor='none', edgecolor='#555',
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
    y_bot = entry_bot - pad*0.5
    x_left  = O1[0] - R_min - pad
    x_right = O3[0] + R_min + pad
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_bot, y_top)
    ax.set_xlabel('横向位置 (m)', fontsize=11)
    ax.set_ylabel('纵向位置 (m)', fontsize=11)
    title_sfx = '（地头边界⊥作业路径）' if is_perp \
        else f'（地头边界与作业路径夹角 θ={theta_deg}°）'
    ax.set_title(f'无交叉鱼尾形转弯路径 {title_sfx}', fontsize=12, fontweight='bold', pad=12)

    return S


# ═══════════════════════════════════════════════════════════════════════════════
R_min  = 3.0
W      = 2.0
angles = [90, 75, 60]

fig, axes = plt.subplots(1, 3, figsize=(24, 11))
fig.patch.set_facecolor('#ffffff')
for ax in axes:
    ax.set_facecolor('#f7f9fc')

print("="*70)
print(f"无交叉鱼尾形转弯路径  R_min={R_min} m, W={W} m")
print("="*70)

for ax, theta_deg in zip(axes, angles):
    draw_no_cross_fishtail(ax, R_min, W, theta_deg)

fig.suptitle(
    f"无交叉鱼尾形转弯路径（梨形变种：$O_2$ 取劣弧，$R_{{min}}={R_min}$ m，$W={W}$ m）",
    fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout(pad=2.5)
# plt.savefig('/home/ubuntu/no_cross_fishtail.png', dpi=150,
#             bbox_inches='tight', facecolor='white')
plt.show()
print("图像已保存至 no_cross_fishtail.png")
