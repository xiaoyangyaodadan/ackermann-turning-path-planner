"""
鱼尾形转弯路径（弧线倒车段版本）
====================================

几何推导（修正版）：
─────────────────────────────────────────────────────────────────────────────
已知：
  O1 = (W/2 - R_min,  -W/2·cot θ)   右转弯圆弧圆心
  O2 = (-W/2 + R_min, +W/2·cot θ)   左转弯圆弧圆心

倒车弧圆心 O3 的确定：
  条件：|O3-O1| = 2R_min，|O3-O2| = 2R_min
  → O3 是两个以 O1、O2 为圆心、2R_min 为半径的圆的交点之一

  两个交点：O3_up（y 较大）和 O3_down（y 较小）
  取 O3 = O3_up（在 O1O2 上方），使倒车弧朝上拱起

切点：
  T1 = (O1 + O3) / 2   （O1 与 O3 外切，切点在连线中点）
  T2 = (O2 + O3) / 2

倒车弧方向判断：
  倒车弧圆心 O3 在上方，T1、T2 在 O3 的下方。
  从 T1 到 T2 的倒车弧，需要取经过 O3 下方的那段弧（劣弧）。
  
  T1 相对 O3 的角度 a1，T2 相对 O3 的角度 a2：
  - 垂直情形：T1 在 O3 左下（约 225°），T2 在 O3 右下（约 315°）
  - 倒车弧为从 a1 顺时针到 a2（即经过 270° 的下方短弧）
  
  通用判断：取顺时针方向的较短弧（劣弧）

右转弯弧（O1，逆时针）：
  从 P1（0°方向）逆时针到 T1
  T1 在 O1 的上方（O3 在 O1 上方，T1 = (O1+O3)/2 在 O1 上方）
  → 从 0° 逆时针转到 T1 的角度（约 90°~135°）

左转弯弧（O2，逆时针）：
  从 T2 逆时针到 P2（180°方向）
  T2 在 O2 的上方
  → 从 T2 的角度逆时针转到 180°
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc

plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ═══════════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def arc_pts_ccw(center, radius, a0_deg, a1_deg, n=300):
    """逆时针圆弧（a0 → a1，保证逆时针方向）"""
    a0 = np.radians(a0_deg)
    a1 = np.radians(a1_deg)
    while a1 < a0:
        a1 += 2 * np.pi
    t = np.linspace(a0, a1, n)
    return center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)


def arc_pts_short(center, radius, a0_deg, a1_deg, n=300):
    """
    取两角度之间的较短弧（劣弧），自动判断顺/逆时针。
    返回点列和实际走向（'ccw' 或 'cw'）。
    """
    a0 = a0_deg % 360
    a1 = a1_deg % 360
    # 顺时针角度差
    cw_diff = (a0 - a1) % 360
    # 逆时针角度差
    ccw_diff = (a1 - a0) % 360
    if ccw_diff <= cw_diff:
        # 逆时针更短
        xs, ys = arc_pts_ccw(center, radius, a0, a0 + ccw_diff)
        return xs, ys, 'ccw', ccw_diff
    else:
        # 顺时针更短
        a0r = np.radians(a0)
        a1r = np.radians(a0 - cw_diff)
        t = np.linspace(a0r, a1r, n)
        xs = center[0] + radius * np.cos(t)
        ys = center[1] + radius * np.sin(t)
        return xs, ys, 'cw', cw_diff


def angle_deg(center, point):
    return np.degrees(np.arctan2(point[1]-center[1], point[0]-center[0])) % 360


def two_circles_intersect(c1, r1, c2, r2):
    """求两圆交点，返回 (上方点, 下方点)"""
    d = np.linalg.norm(c2 - c1)
    if d > r1 + r2 + 1e-9 or d < abs(r1 - r2) - 1e-9:
        raise ValueError(f"两圆不相交：d={d:.3f}, r1+r2={r1+r2:.3f}")
    a = (r1**2 - r2**2 + d**2) / (2 * d)
    h = np.sqrt(max(r1**2 - a**2, 0))
    mid = c1 + a * (c2 - c1) / d
    perp = h * np.array([-(c2[1]-c1[1]), c2[0]-c1[0]]) / d
    p_up   = mid + perp
    p_down = mid - perp
    if p_up[1] < p_down[1]:
        p_up, p_down = p_down, p_up
    return p_up, p_down


def add_arrow_on_arc(ax, center, radius, angle_mid_deg, direction, color, lw=1.8, da=0.18):
    """在圆弧中点添加方向箭头，direction='ccw' 或 'cw'"""
    am = np.radians(angle_mid_deg)
    if direction == 'ccw':
        ax.annotate('',
            xy    =(center[0]+radius*np.cos(am+da), center[1]+radius*np.sin(am+da)),
            xytext=(center[0]+radius*np.cos(am-da), center[1]+radius*np.sin(am-da)),
            arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=7)
    else:
        ax.annotate('',
            xy    =(center[0]+radius*np.cos(am-da), center[1]+radius*np.sin(am-da)),
            xytext=(center[0]+radius*np.cos(am+da), center[1]+radius*np.sin(am+da)),
            arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=7)


# ═══════════════════════════════════════════════════════════════════════════════
# 核心绘图函数
# ═══════════════════════════════════════════════════════════════════════════════

def draw_fishtail_arc(ax, R_min, W, theta_deg):
    theta = np.radians(theta_deg)
    is_perp = abs(theta_deg - 90) < 0.5
    cot_t = 0.0 if is_perp else np.cos(theta) / np.sin(theta)

    # ── 基础坐标 ──────────────────────────────────────────────────────────────
    P1 = np.array([ W/2,  -W/2 * cot_t])
    P2 = np.array([-W/2,  +W/2 * cot_t])
    O1 = np.array([P1[0] - R_min, P1[1]])
    O2 = np.array([P2[0] + R_min, P2[1]])

    # ── 求 O3（取上方交点，使倒车弧朝上拱起）────────────────────────────────
    O3_up, O3_down = two_circles_intersect(O1, 2*R_min, O2, 2*R_min)
    O3 = O3_up   # O3 在 O1O2 上方

    # ── 切点 ──────────────────────────────────────────────────────────────────
    T1 = (O1 + O3) / 2   # O1 圆与倒车弧切点
    T2 = (O2 + O3) / 2   # O2 圆与倒车弧切点

    # ── 各圆弧角度 ────────────────────────────────────────────────────────────
    a_P1_O1 = angle_deg(O1, P1)    # ≈ 0°
    a_T1_O1 = angle_deg(O1, T1)    # T1 在 O1 的角度（上方，约 60°~90°）

    a_T1_O3 = angle_deg(O3, T1)    # T1 在 O3 的角度（下方，约 210°~270°）
    a_T2_O3 = angle_deg(O3, T2)    # T2 在 O3 的角度（下方，约 270°~330°）

    a_T2_O2 = angle_deg(O2, T2)    # T2 在 O2 的角度（上方，约 90°~120°）
    a_P2_O2 = angle_deg(O2, P2)    # ≈ 180°

    # ── 倒车弧：取 T1→T2 的劣弧（顺时针，经过 O3 下方）────────────────────
    # 由于 O3 在上方，T1、T2 都在 O3 下方
    # 从 T1 顺时针到 T2（经过最低点，即劣弧）
    x3, y3, rev_dir, rev_angle = arc_pts_short(O3, R_min, a_T1_O3, a_T2_O3)
    rev_arc_len = R_min * np.radians(rev_angle)

    # ── 右转弯弧（O1，逆时针，从 P1 到 T1）──────────────────────────────────
    x1, y1 = arc_pts_ccw(O1, R_min, a_P1_O1, a_T1_O1)
    arc1_angle = (a_T1_O1 - a_P1_O1) % 360
    arc1_len = R_min * np.radians(arc1_angle)

    # ── 左转弯弧（O2，逆时针，从 T2 到 P2）──────────────────────────────────
    x2, y2 = arc_pts_ccw(O2, R_min, a_T2_O2, a_P2_O2)
    arc2_angle = (a_P2_O2 - a_T2_O2) % 360
    arc2_len = R_min * np.radians(arc2_angle)

    S = arc1_len + rev_arc_len + arc2_len

    print(f"  theta={theta_deg:3d}°: O3={np.round(O3,2)}")
    print(f"  T1={np.round(T1,2)}, T2={np.round(T2,2)}")
    print(f"  角度: 右转弯={arc1_angle:.1f}°, 倒车弧={rev_angle:.1f}°({rev_dir}), 左转弯={arc2_angle:.1f}°")
    print(f"  弧长: 右={arc1_len:.3f}, 倒车={rev_arc_len:.3f}, 左={arc2_len:.3f}, S={S:.3f}")

    # ── 地头边界线 ────────────────────────────────────────────────────────────
    bnd_half = R_min * 3.0
    bnd_xs = np.array([-bnd_half, bnd_half])
    bnd_ys = (-cot_t * bnd_xs) if not is_perp else np.zeros(2)
    ax.plot(bnd_xs, bnd_ys, color='#1a1a1a', linewidth=2.5, zorder=4,
            label='地头边界线')

    # ── 辅助圆（虚线）────────────────────────────────────────────────────────
    for O, col in [(O1, '#888'), (O2, '#888'), (O3, '#b07030')]:
        ax.add_patch(plt.Circle(O, R_min, color=col, fill=False,
                                linestyle='--', linewidth=1.2, alpha=0.6, zorder=2))
    ax.add_patch(plt.Circle([9999,9999], 0.01, color='#888', fill=False,
                             linestyle='--', label='转弯辅助圆（$O_1$/$O_2$）'))
    ax.add_patch(plt.Circle([9999,9999], 0.01, color='#b07030', fill=False,
                             linestyle='--', label='倒车辅助圆（$O_3$）'))

    # ── 绘制三段圆弧 ──────────────────────────────────────────────────────────
    ax.plot(x1, y1, color='#d62828', linewidth=2.8, zorder=5, label='驶入侧转弯圆弧')
    ax.plot(x3, y3, color='#e07b00', linewidth=2.8, zorder=5,
            label=f'倒车弧（{rev_dir.upper()}，$R_{{min}}$）')
    ax.plot(x2, y2, color='#1d6fa4', linewidth=2.8, zorder=5, label='驶出侧转弯圆弧')

    # 方向箭头
    add_arrow_on_arc(ax, O1, R_min, (a_P1_O1 + a_T1_O1)/2 % 360, 'ccw', '#d62828')
    mid_rev = (a_T1_O3 + a_T2_O3) / 2
    if rev_dir == 'cw':
        mid_rev = (a_T1_O3 - rev_angle/2) % 360
    add_arrow_on_arc(ax, O3, R_min, mid_rev, rev_dir, '#e07b00')
    mid_arc2 = (a_T2_O2 + a_P2_O2) / 2
    if a_P2_O2 < a_T2_O2:
        mid_arc2 = (a_T2_O2 + a_P2_O2 + 360) / 2
    add_arrow_on_arc(ax, O2, R_min, mid_arc2 % 360, 'ccw', '#1d6fa4')

    # ── 驶入/驶出直线 ─────────────────────────────────────────────────────────
    entry_len = R_min * 1.6
    ax.plot([W/2, W/2], [P1[1]-entry_len, P1[1]], color='#d62828',
            linewidth=2.5, zorder=5, label='驶入路径')
    ax.annotate('', xy=(W/2, P1[1]-0.1), xytext=(W/2, P1[1]-entry_len*0.55),
                arrowprops=dict(arrowstyle='->', color='#d62828', lw=2.0), zorder=6)
    ax.plot([-W/2, -W/2], [P2[1], P2[1]-entry_len], color='#1d6fa4',
            linewidth=2.5, zorder=5, label='驶出路径')
    ax.annotate('', xy=(-W/2, P2[1]-entry_len*0.55), xytext=(-W/2, P2[1]-0.1),
                arrowprops=dict(arrowstyle='->', color='#1d6fa4', lw=2.0), zorder=6)

    # ── 标注：切点、转向点、圆心 ──────────────────────────────────────────────
    for T, lbl, dx, dy in [(T1,'$T_1$', 0.15, 0.20), (T2,'$T_2$',-0.15, 0.20)]:
        ax.plot(*T, 's', color='#e07b00', markersize=6, zorder=8)
        ax.text(T[0]+dx, T[1]+dy, lbl, fontsize=10, ha='center',
                color='#b05000', zorder=8)
    for P, lbl, dx, dy in [(P1,'$P_1$', 0.18,-0.30), (P2,'$P_2$',-0.18,-0.30)]:
        ax.plot(*P, 'o', color='#555', markersize=5, zorder=7)
        ax.text(P[0]+dx, P[1]+dy, lbl, fontsize=11, ha='center', color='#444')
    for O, lbl, dx, dy, col in [
            (O1,'$O_1$', 0.18,-0.28,'black'),
            (O2,'$O_2$',-0.18,-0.28,'black'),
            (O3,'$O_3$', 0.22, 0.15,'#b07030')]:
        ax.plot(*O, 'o', color=col, markersize=5, zorder=7)
        ax.text(O[0]+dx, O[1]+dy, lbl, fontsize=13, ha='center', color=col)

    # ── 半径标注 ──────────────────────────────────────────────────────────────
    for O, ang_r, dx_t, dy_t, col in [
            (O1, 50,  0.22, 0.05, '#555'),
            (O2, 130,-0.60, 0.05, '#555'),
            (O3, 270, 0.18, 0.00, '#b07030')]:
        ang = np.radians(ang_r)
        tip = (O[0]+R_min*np.cos(ang), O[1]+R_min*np.sin(ang))
        ax.annotate('', xy=tip, xytext=tuple(O),
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.1,
                                    linestyle='dashed'), zorder=4)
        mid = (O[0]+R_min*np.cos(ang)*0.52+dx_t, O[1]+R_min*np.sin(ang)*0.52+dy_t)
        ax.text(*mid, '$R_{min}$', fontsize=10, color=col)

    # ── 尺寸标注：W ───────────────────────────────────────────────────────────
    y_w = min(P1[1], P2[1]) - 0.55
    ax.annotate('', xy=(W/2, y_w), xytext=(-W/2, y_w),
                arrowprops=dict(arrowstyle='<->', color='#222', lw=1.5))
    ax.text(0, y_w-0.3, f'$W$ = {W} m', ha='center', fontsize=11)

    # ── theta 角度标注 ────────────────────────────────────────────────────────
    if not is_perp:
        arc_p = Arc(tuple(P1), 1.0, 1.0, angle=0,
                    theta1=90, theta2=90+theta_deg,
                    color='#7b2d8b', lw=1.8, zorder=6)
        ax.add_patch(arc_p)
        mid_a = np.radians((90 + 90+theta_deg) / 2)
        ax.text(P1[0]+0.65*np.cos(mid_a), P1[1]+0.65*np.sin(mid_a),
                r'$\theta$', fontsize=13, color='#7b2d8b', zorder=7)

    # ── 公式文本框 ────────────────────────────────────────────────────────────
    formula = (f"$R_{{min}}={R_min}$ m,  $W={W}$ m\n"
               f"右转弯弧 {arc1_angle:.0f}° + 倒车弧 {rev_angle:.0f}° + 左转弯弧 {arc2_angle:.0f}°\n"
               f"调头总路径 $S$ = {S:.2f} m")
    ax.text(0.02, 0.02, formula, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#fffde7',
                      edgecolor='#bbb', alpha=0.92))

    # ── 图例 ──────────────────────────────────────────────────────────────────
    handles = [
        mpatches.Patch(color='#d62828', label='驶入路径 / 右转弯圆弧'),
        mpatches.Patch(color='#1d6fa4', label='驶出路径 / 左转弯圆弧'),
        mpatches.Patch(color='#e07b00', label='倒车弧（$R_{min}$）'),
        mpatches.Patch(color='#1a1a1a', label='地头边界线'),
        mpatches.Patch(facecolor='none', edgecolor='#888',
                       linestyle='--', label='转弯辅助圆（$O_1$/$O_2$）'),
        mpatches.Patch(facecolor='none', edgecolor='#b07030',
                       linestyle='--', label='倒车辅助圆（$O_3$）'),
    ]
    ax.legend(handles=handles, loc='upper right', fontsize=9,
              framealpha=0.92, edgecolor='#ccc')

    # ── 坐标轴 ────────────────────────────────────────────────────────────────
    ax.grid(True, linestyle=':', alpha=0.35, color='#aaa')
    ax.set_aspect('equal')
    all_y = [P1[1]-entry_len, P2[1]-entry_len,
             O1[1]-R_min, O2[1]-R_min, O3[1]+R_min*1.1]
    ax.set_xlim(-R_min*2.6, R_min*2.6)
    ax.set_ylim(min(all_y)*1.05, max(all_y)+R_min*0.5)
    ax.set_xlabel('横向位置 (m)', fontsize=11)
    ax.set_ylabel('纵向位置 (m)', fontsize=11)
    title_sfx = '（地头边界⊥作业路径）' if is_perp \
        else f'（地头边界与作业路径夹角 θ={theta_deg}°）'
    ax.set_title(f'鱼尾形转弯路径（弧线倒车）{title_sfx}',
                 fontsize=12, fontweight='bold', pad=12)
    return S


# ═══════════════════════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════════════════════

R_min  = 6.0
W      = 2.0
angles = [90, 75, 55]

fig, axes = plt.subplots(1, 3, figsize=(24, 11))
fig.patch.set_facecolor('#ffffff')
for ax in axes:
    ax.set_facecolor('#f7f9fc')

for ax, theta_deg in zip(axes, angles):
    draw_fishtail_arc(ax, R_min, W, theta_deg)

fig.suptitle('鱼尾形转弯路径——弧线倒车段版本（农机调头路径规划）',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout(pad=2.5)
# plt.savefig('/home/ubuntu/fishtail_arc_reverse.png', dpi=150,
#             bbox_inches='tight', facecolor='white')
plt.show()
print("图像已保存至 fishtail_arc_reverse.png")
