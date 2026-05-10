"""
梨形转弯路径绘制
================

几何关系（参考原书图4-7、图4-8）：
─────────────────────────────────────────────────────────────────────────────
坐标系（以 M 为原点，y 轴为作业路径方向）：
  驶入路径：x = +W/2（右侧），向上行驶
  驶出路径：x = -W/2（左侧），向上行驶
  M = (0, 0)

三段弧圆心（半径均为 R_min，三圆两两外切）：
  O3 = (W/2 + R_min,  P1.y)   右侧小弧圆心
  O1 = (-W/2 - R_min, P2.y)   左侧小弧圆心
  O2 在 O1O3 垂直平分线上方    上方大弧圆心

切点（外切圆切点在连心线中点）：
  T1 = (O2 + O3) / 2
  T2 = (O2 + O1) / 2

路径顺序（农机行驶方向）：
  驶入路径（向上）→ P1
  → 右侧小弧（O3，顺时针，P1→T1，角度 β）
  → 上方大弧（O2，逆时针，T1→T2，角度 π+2α）
  → 左侧小弧（O1，顺时针，T2→P2，角度 β）
  → P2 → 驶出路径（向上）

注意：左右两侧小弧是顺时针（CW），上方大弧是逆时针（CCW）。
这样农机在 P1 朝上，经右侧顺时针小弧向右转，
再经上方逆时针大弧绕一圈，
再经左侧顺时针小弧向左转，到 P2 朝上。

角度关系：
  α = arccos((2R_min+W)/(4R_min))  [垂直情形]
  α = arccos(|O1O3|/(4R_min))      [非垂直情形]
  β = α
  S = (π + 4α) · R_min
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc

plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def arc_pts(center, radius, a0_deg, a1_deg, direction='ccw', n=400):
    """生成圆弧点列，direction='ccw' 逆时针，'cw' 顺时针"""
    a0 = np.radians(a0_deg % 360)
    a1 = np.radians(a1_deg % 360)
    if direction == 'ccw':
        while a1 <= a0:
            a1 += 2 * np.pi
    else:  # cw
        while a1 >= a0:
            a1 -= 2 * np.pi
    t = np.linspace(a0, a1, n)
    return center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)


def add_arrow_on_arc(ax, center, radius, angle_mid_deg, direction, color, lw=1.8, da=0.10):
    """在圆弧中点处添加方向箭头"""
    am = np.radians(angle_mid_deg)
    sign = 1 if direction == 'ccw' else -1
    ax.annotate('',
        xy    =(center[0]+radius*np.cos(am+sign*da), center[1]+radius*np.sin(am+sign*da)),
        xytext=(center[0]+radius*np.cos(am-sign*da), center[1]+radius*np.sin(am-sign*da)),
        arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=7)


def angle_from(center, point):
    """计算 point 相对于 center 的角度（度，0-360）"""
    return np.degrees(np.arctan2(point[1]-center[1], point[0]-center[0])) % 360


def draw_pear_turn(ax, R_min, W, theta_deg):
    """绘制梨形转弯路径"""
    theta = np.radians(theta_deg)
    is_perp = abs(theta_deg - 90) < 0.5
    cot_t = 0.0 if is_perp else np.cos(theta) / np.sin(theta)

    # ── 关键坐标 ──────────────────────────────────────────────────────────────
    P1 = np.array([ W/2,  -W/2 * cot_t])   # 驶入路径与地头边界线交点
    P2 = np.array([-W/2,   W/2 * cot_t])   # 驶出路径与地头边界线交点
    M  = (P1 + P2) / 2                      # 中点，= (0,0)

    O3 = np.array([P1[0] + R_min, P1[1]])   # 右侧小弧圆心（P1 右侧 R_min）
    O1 = np.array([P2[0] - R_min, P2[1]])   # 左侧小弧圆心（P2 左侧 R_min）

    # O1O3 中点和长度
    O1O3_mid = (O1 + O3) / 2               # = M = (0,0)
    O1O3_len = np.linalg.norm(O3 - O1)
    half_d   = O1O3_len / 2

    if 2 * R_min <= half_d:
        raise ValueError(f"R_min={R_min} 太小，无法构成梨形路径")

    # O2 在 O1O3 垂直平分线上方
    u_O1O3 = (O3 - O1) / O1O3_len          # O1→O3 单位向量
    u_perp  = np.array([-u_O1O3[1], u_O1O3[0]])  # 逆时针旋转 90°
    if u_perp[1] < 0:
        u_perp = -u_perp                    # 确保指向上方（y>0）
    h  = np.sqrt((2 * R_min)**2 - half_d**2)
    O2 = O1O3_mid + h * u_perp

    # 切点
    T1 = (O2 + O3) / 2   # O2-O3 外切点
    T2 = (O2 + O1) / 2   # O2-O1 外切点

    # 各弧角度
    # 右侧小弧（O3，顺时针）：从 P1（O3 的 180°）到 T1
    P1_ang_O3 = angle_from(O3, P1)   # ≈ 180°
    T1_ang_O3 = angle_from(O3, T1)   # 在上方，约 (180°+β)

    # 上方大弧（O2，逆时针）：从 T1 到 T2
    T1_ang_O2 = angle_from(O2, T1)
    T2_ang_O2 = angle_from(O2, T2)

    # 左侧小弧（O1，顺时针）：从 T2 到 P2（O1 的 0°）
    T2_ang_O1 = angle_from(O1, T2)
    P2_ang_O1 = angle_from(O1, P2)   # ≈ 0°

    # 弧长计算
    def arc_span_cw(a_start, a_end):
        """顺时针从 a_start 到 a_end 的角度（度）"""
        span = (a_start - a_end) % 360
        return span

    def arc_span_ccw(a_start, a_end):
        """逆时针从 a_start 到 a_end 的角度（度）"""
        span = (a_end - a_start) % 360
        return span

    span3 = arc_span_cw(P1_ang_O3, T1_ang_O3)    # 右侧小弧（顺时针）
    span2 = arc_span_ccw(T1_ang_O2, T2_ang_O2)   # 上方大弧（逆时针）
    span1 = arc_span_cw(T2_ang_O1, P2_ang_O1)    # 左侧小弧（顺时针）

    L3 = R_min * np.radians(span3)
    L2 = R_min * np.radians(span2)
    L1 = R_min * np.radians(span1)
    S  = L1 + L2 + L3

    # α 角（原书公式）
    cos_alpha = half_d / (2 * R_min)
    alpha_deg = np.degrees(np.arccos(np.clip(cos_alpha, -1, 1)))

    print(f"  θ={theta_deg:3d}°: α=β={alpha_deg:.2f}°")
    print(f"  O1={np.round(O1,3)}, O2={np.round(O2,3)}, O3={np.round(O3,3)}")
    print(f"  T1={np.round(T1,3)}, T2={np.round(T2,3)}")
    print(f"  弧3(CW): {P1_ang_O3:.1f}°→{T1_ang_O3:.1f}° (span={span3:.1f}°)")
    print(f"  弧2(CCW): {T1_ang_O2:.1f}°→{T2_ang_O2:.1f}° (span={span2:.1f}°)")
    print(f"  弧1(CW): {T2_ang_O1:.1f}°→{P2_ang_O1:.1f}° (span={span1:.1f}°)")
    print(f"  S = {S:.4f} m  (理论值 (π+4α)R = {(np.pi+4*np.radians(alpha_deg))*R_min:.4f})")

    # ── 地头边界线 ────────────────────────────────────────────────────────────
    bnd_half = (R_min + W/2) * 1.6
    bnd_xs = np.array([-bnd_half, bnd_half])
    bnd_ys = (-cot_t * bnd_xs) if not is_perp else np.zeros(2)
    ax.plot(bnd_xs, bnd_ys, color='#1a1a1a', linewidth=2.5, zorder=4,
            label='地头边界线')

    # ── 辅助圆（虚线）────────────────────────────────────────────────────────
    ax.add_patch(plt.Circle(O1, R_min, color='#888888', fill=False,
                            linestyle='--', linewidth=1.2, alpha=0.6, zorder=2))
    ax.add_patch(plt.Circle(O2, R_min, color='#4a90d9', fill=False,
                            linestyle='--', linewidth=1.2, alpha=0.6, zorder=2))
    ax.add_patch(plt.Circle(O3, R_min, color='#e07b00', fill=False,
                            linestyle='--', linewidth=1.2, alpha=0.6, zorder=2))

    # ── 右侧小弧（O3，顺时针，P1→T1，红色）──────────────────────────────────
    x3, y3 = arc_pts(O3, R_min, P1_ang_O3, T1_ang_O3, direction='cw')
    ax.plot(x3, y3, color='#d62828', linewidth=2.8, zorder=5,
            label='右侧小弧（$O_3$）')
    mid3 = (P1_ang_O3 - span3 * 0.5) % 360
    add_arrow_on_arc(ax, O3, R_min, mid3, 'cw', '#d62828')

    # ── 上方大弧（O2，逆时针，T1→T2，橙红色）───────────────────────────────
    x2, y2 = arc_pts(O2, R_min, T1_ang_O2, T2_ang_O2, direction='ccw')
    ax.plot(x2, y2, color='#c0392b', linewidth=2.8, zorder=5,
            label='上方大弧（$O_2$）')
    mid2 = (T1_ang_O2 + span2 * 0.5) % 360
    add_arrow_on_arc(ax, O2, R_min, mid2, 'ccw', '#c0392b')

    # ── 左侧小弧（O1，顺时针，T2→P2，深红色）───────────────────────────────
    x1, y1 = arc_pts(O1, R_min, T2_ang_O1, P2_ang_O1, direction='cw')
    ax.plot(x1, y1, color='#922b21', linewidth=2.8, zorder=5,
            label='左侧小弧（$O_1$）')
    mid1 = (T2_ang_O1 - span1 * 0.5) % 360
    add_arrow_on_arc(ax, O1, R_min, mid1, 'cw', '#922b21')

    # ── 驶入路径（x=W/2，向上行驶，红色）────────────────────────────────────
    entry_len = R_min * 1.6
    ax.plot([W/2, W/2], [P1[1] - entry_len, P1[1]],
            color='#d62828', linewidth=2.5, zorder=5, label='驶入路径')
    ax.annotate('', xy=(W/2, P1[1]-0.1), xytext=(W/2, P1[1]-entry_len*0.55),
                arrowprops=dict(arrowstyle='->', color='#d62828', lw=2.0), zorder=6)

    # ── 驶出路径（x=-W/2，向上行驶，深红色）─────────────────────────────────
    ax.plot([-W/2, -W/2], [P2[1] - entry_len, P2[1]],
            color='#922b21', linewidth=2.5, zorder=5, label='驶出路径')
    ax.annotate('', xy=(-W/2, P2[1]-0.1), xytext=(-W/2, P2[1]-entry_len*0.55),
                arrowprops=dict(arrowstyle='->', color='#922b21', lw=2.0), zorder=6)

    # ── 关键点标注 ────────────────────────────────────────────────────────────
    for P, lbl, dx, dy in [
            (P1, '$P_1$',  0.22, -0.35),
            (P2, '$P_2$', -0.22, -0.35),
            (M,  '$M$',    0.00, -0.38),
            (T1, '$T_1$',  0.25,  0.15),
            (T2, '$T_2$', -0.25,  0.15)]:
        ax.plot(*P, 'o', color='#444', markersize=5, zorder=8)
        ax.text(P[0]+dx, P[1]+dy, lbl, fontsize=11, ha='center', color='#333')

    # ── 圆心标注 ──────────────────────────────────────────────────────────────
    for O, lbl, dx, dy, col in [
            (O1, '$O_1$', -0.28, -0.38, '#555'),
            (O2, '$O_2$',  0.28,  0.22, '#1d6fa4'),
            (O3, '$O_3$',  0.28, -0.38, '#b05000')]:
        ax.plot(*O, 'o', color=col, markersize=5, zorder=8)
        ax.text(O[0]+dx, O[1]+dy, lbl, fontsize=13, ha='center', color=col)

    # ── 半径标注 ──────────────────────────────────────────────────────────────
    for O, col in [(O3, '#b05000'), (O2, '#1d6fa4')]:
        tip = (O[0], O[1] + R_min)
        ax.annotate('', xy=tip, xytext=tuple(O),
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.1,
                                    linestyle='dashed'), zorder=4)
        ax.text(O[0]+0.18, O[1]+R_min*0.5, '$R_{min}$', fontsize=9, color=col)

    # ── 尺寸标注：W ───────────────────────────────────────────────────────────
    y_w = min(P1[1], P2[1]) - 0.55
    ax.annotate('', xy=(W/2, y_w), xytext=(-W/2, y_w),
                arrowprops=dict(arrowstyle='<->', color='#222', lw=1.5))
    ax.text(0, y_w - 0.38, f'$W$ = {W} m', ha='center', fontsize=11)

    # ── α、β 角度标注 ─────────────────────────────────────────────────────────
    # α 在 O1 处（O1M 与 O1O2 夹角）
    O1M_ang  = angle_from(O1, M)
    O1O2_ang = angle_from(O1, O2)
    a_lo = min(O1M_ang, O1O2_ang)
    a_hi = max(O1M_ang, O1O2_ang)
    if a_hi - a_lo > 180:
        a_lo, a_hi = a_hi, a_lo + 360
    arc_a = Arc(tuple(O1), R_min*0.55, R_min*0.55, angle=0,
                theta1=a_lo % 360, theta2=a_hi % 360,
                color='#7b2d8b', lw=1.6, zorder=6)
    ax.add_patch(arc_a)
    mid_a = np.radians((a_lo + a_hi) / 2)
    ax.text(O1[0]+R_min*0.38*np.cos(mid_a), O1[1]+R_min*0.38*np.sin(mid_a),
            r'$\alpha$', fontsize=12, color='#7b2d8b', zorder=7)

    # β 在 O3 处（O3M 与 O3O2 夹角）
    O3M_ang  = angle_from(O3, M)
    O3O2_ang = angle_from(O3, O2)
    b_lo = min(O3M_ang, O3O2_ang)
    b_hi = max(O3M_ang, O3O2_ang)
    if b_hi - b_lo > 180:
        b_lo, b_hi = b_hi, b_lo + 360
    arc_b = Arc(tuple(O3), R_min*0.55, R_min*0.55, angle=0,
                theta1=b_lo % 360, theta2=b_hi % 360,
                color='#1a7b2d', lw=1.6, zorder=6)
    ax.add_patch(arc_b)
    mid_b = np.radians((b_lo + b_hi) / 2)
    ax.text(O3[0]+R_min*0.38*np.cos(mid_b), O3[1]+R_min*0.38*np.sin(mid_b),
            r'$\beta$', fontsize=12, color='#1a7b2d', zorder=7)

    # ── θ 角度标注（非垂直情形）──────────────────────────────────────────────
    if not is_perp:
        arc_t = Arc(tuple(P1), 1.0, 1.0, angle=0,
                    theta1=90, theta2=90+theta_deg,
                    color='#7b2d8b', lw=1.8, zorder=6)
        ax.add_patch(arc_t)
        mid_t = np.radians((90 + 90+theta_deg) / 2)
        ax.text(P1[0]+0.65*np.cos(mid_t), P1[1]+0.65*np.sin(mid_t),
                r'$\theta$', fontsize=13, color='#7b2d8b', zorder=7)

    # ── 公式文本框 ────────────────────────────────────────────────────────────
    if is_perp:
        formula = (f"$R_{{min}}={R_min}$ m,  $W={W}$ m\n"
                   f"$\\alpha=\\beta=\\arccos\\frac{{2R_{{min}}+W}}{{4R_{{min}}}}={alpha_deg:.1f}°$\n"
                   f"$S=(\\pi+4\\alpha)R_{{min}}={S:.3f}$ m")
    else:
        formula = (f"$R_{{min}}={R_min}$ m,  $W={W}$ m,  $\\theta={theta_deg}°$\n"
                   f"$|O_1O_3|={O1O3_len:.3f}$ m\n"
                   f"$\\alpha=\\arccos\\frac{{|O_1O_3|}}{{4R_{{min}}}}={alpha_deg:.1f}°$\n"
                   f"$S=(\\pi+4\\alpha)R_{{min}}={S:.3f}$ m")
    ax.text(0.02, 0.02, formula, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fffde7',
                      edgecolor='#bbb', alpha=0.92))

    # ── 图例 ──────────────────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(color='#d62828', label='驶入路径 / 右侧小弧（$O_3$）'),
        mpatches.Patch(color='#c0392b', label='上方大弧（$O_2$）'),
        mpatches.Patch(color='#922b21', label='左侧小弧（$O_1$）/ 驶出路径'),
        mpatches.Patch(color='#1a1a1a', label='地头边界线'),
        mpatches.Patch(facecolor='none', edgecolor='#888888',
                       linestyle='--', label='辅助圆 $O_1$'),
        mpatches.Patch(facecolor='none', edgecolor='#4a90d9',
                       linestyle='--', label='辅助圆 $O_2$'),
        mpatches.Patch(facecolor='none', edgecolor='#e07b00',
                       linestyle='--', label='辅助圆 $O_3$'),
    ]
    ax.legend(handles=handles, loc='upper right', fontsize=8.5,
              framealpha=0.92, edgecolor='#ccc')

    # ── 坐标轴设置 ────────────────────────────────────────────────────────────
    ax.grid(True, linestyle=':', alpha=0.35, color='#aaa')
    ax.set_aspect('equal')
    y_top = O2[1] + R_min + 0.8
    y_bot = min(P1[1], P2[1]) - entry_len * 1.15
    x_left  = O1[0] - R_min - 0.8
    x_right = O3[0] + R_min + 0.8
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(y_bot, y_top)
    ax.set_xlabel('横向位置 (m)', fontsize=11)
    ax.set_ylabel('纵向位置 (m)', fontsize=11)
    title_sfx = '（地头边界⊥作业路径）' if is_perp \
        else f'（地头边界与作业路径夹角 θ={theta_deg}°）'
    ax.set_title(f'梨形转弯路径 {title_sfx}', fontsize=12, fontweight='bold', pad=12)

    return S


# ═══════════════════════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════════════════════

R_min  = 3.0
W      = 2.0
angles = [90, 75, 45]

fig, axes = plt.subplots(1, 3, figsize=(24, 11))
fig.patch.set_facecolor('#ffffff')
for ax in axes:
    ax.set_facecolor('#f7f9fc')

print("=" * 70)
print(f"梨形转弯路径参数：R_min={R_min} m, W={W} m")
print("=" * 70)

for ax, theta_deg in zip(axes, angles):
    draw_pear_turn(ax, R_min, W, theta_deg)

fig.suptitle('梨形转弯路径（农机调头路径规划，三段弧半径均为 $R_{min}$）',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout(pad=2.5)
# plt.savefig('/home/ubuntu/pear_turn.png', dpi=150,
#             bbox_inches='tight', facecolor='white')
plt.show()
print("图像已保存至 pear_turn.png")
