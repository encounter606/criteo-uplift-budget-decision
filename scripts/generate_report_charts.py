import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = PROJECT_ROOT / 'outputs/dashboard_summary.json'
FIG_DIR = PROJECT_ROOT / 'outputs/figures'

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_marginal_cliff(summary):
    deciles = summary['policies']['conversion_highest']['decile_segments']
    labels = [f"{d['start_pct']}-{d['end_pct']}%" for d in deciles]
    points = np.array([d['per_10k_selected'] for d in deciles])
    ci_low = np.array([d['ci95_per_10k_selected'][0] for d in deciles])
    ci_high = np.array([d['ci95_per_10k_selected'][1] for d in deciles])
    yerr = np.vstack([points - ci_low, ci_high - points])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={'width_ratios': [1.35, 1.0]})

    colors = ['#1d4ed8' if i < 2 else '#94a3b8' for i in range(len(deciles))]
    x = np.arange(len(labels))
    bars = ax1.bar(x, points, color=colors, width=0.62, alpha=0.9, edgecolor='none', zorder=3)
    ax1.errorbar(x, points, yerr=yerr, fmt='none', ecolor='#1e293b', elinewidth=1.3, capsize=4, zorder=4)

    # Break-even conversion gap under base scenario (cost=1200, margin=100 -> 12.0 per 10k)
    ax1.axhline(12.0, color='#dc2626', linestyle='--', linewidth=1.4, zorder=5, label='基础竞价盈亏平衡线 (12.0 人/万人)')
    ax1.axhline(0.0, color='#475569', linestyle='-', linewidth=0.9, zorder=2)
    ax1.axvline(1.5, color='#0f172a', linestyle=':', linewidth=1.5, zorder=5)
    ax1.text(1.58, 92, '← 20% 预设主名额线（增量集中于 Top 10%，20% 后彻底贴零）→', fontsize=9.0, fontweight='bold', color='#0f172a')

    for idx, bar in enumerate(bars):
        val = points[idx]
        offset = 6.5 if idx < 2 else (4.5 if val >= 0 else -8.0)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            (ci_high[idx] + 2.8) if idx < 2 else (max(ci_high[idx], 0) + 2.2),
            f'{val:+.1f}',
            ha='center',
            va='bottom',
            fontsize=8.8,
            fontweight='bold' if idx < 2 else 'normal',
            color='#1e3a8a' if idx < 2 else '#475569',
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, fontsize=9)
    ax1.set_ylabel('每万名被选用户组间转化差（人）', fontsize=10.5)
    ax1.set_title('A. 按转化模型排名的十分位边际增量断崖（90万测试集）', fontsize=11.5, fontweight='bold', pad=12)
    ax1.set_ylim(-18, 122)
    ax1.grid(axis='y', linestyle='--', alpha=0.35, zorder=0)
    ax1.legend(loc='upper right', frameon=True, fontsize=9)

    # Right subplot: Decision segments net contribution in base scenario
    segs = summary['policies']['conversion_highest']['decision_segments'][:2]
    seg_names = ['前 20% 优先人群\n(18万测试样本)', '新增 20%~50% 扩量段\n(27万测试样本)']
    margin, auction_cost, low_cost, retain = 100.0, 1200.0, 200.0, 0.70

    auc_vals = [s['per_10k_selected'] * margin - auction_cost for s in segs]
    auc_low = [s['ci95_per_10k_selected'][0] * margin - auction_cost for s in segs]
    auc_high = [s['ci95_per_10k_selected'][1] * margin - auction_cost for s in segs]

    low_vals = [s['per_10k_selected'] * margin * retain - low_cost for s in segs]
    low_low = [s['ci95_per_10k_selected'][0] * margin * retain - low_cost for s in segs]
    low_high = [s['ci95_per_10k_selected'][1] * margin * retain - low_cost for s in segs]

    sx = np.arange(len(seg_names))
    w = 0.32
    b1 = ax2.bar(sx - w / 2, auc_vals, width=w, color='#2563eb', label='竞价渠道 (1,200元/万人)', zorder=3)
    b2 = ax2.bar(sx + w / 2, low_vals, width=w, color='#0d9488', label='低价备选渠道 (200元, 保留70%)', zorder=3)
    ax2.errorbar(
        sx - w / 2, auc_vals,
        yerr=[np.array(auc_vals) - np.array(auc_low), np.array(auc_high) - np.array(auc_vals)],
        fmt='none', ecolor='#1e293b', capsize=4, zorder=4,
    )
    ax2.errorbar(
        sx + w / 2, low_vals,
        yerr=[np.array(low_vals) - np.array(low_low), np.array(low_high) - np.array(low_vals)],
        fmt='none', ecolor='#1e293b', capsize=4, zorder=4,
    )
    ax2.axhline(0, color='#dc2626', linewidth=1.1, linestyle='-')

    for bars_group, highs, lows in [(b1, auc_high, auc_low), (b2, low_high, low_low)]:
        for i, bar in enumerate(bars_group):
            v = bar.get_height()
            y_pos = highs[i] + 180 if v >= 0 else lows[i] - 360
            ax2.text(
                bar.get_x() + bar.get_width() / 2, y_pos,
                f'{v:+,.0f}元', ha='center', va='bottom', fontsize=9, fontweight='bold',
                color='#0f172a' if v >= 0 else '#b91c1c',
            )

    ax2.set_xticks(sx)
    ax2.set_xticklabels(seg_names, fontsize=9.8)
    ax2.set_ylabel('模拟净贡献（元 / 万名被选用户）', fontsize=10.5)
    ax2.set_title('B. 基础情景分段净贡献对比（毛利=100元/转化）', fontsize=11.5, fontweight='bold', pad=12)
    ax2.set_ylim(-2100, 6000)
    ax2.grid(axis='y', linestyle='--', alpha=0.35, zorder=0)
    ax2.legend(loc='upper right', frameon=True, fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / '01_marginal_cliff_and_budget.png'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out


def plot_policy_curves(summary):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))

    styles = {
        'conversion_highest': ('#1d4ed8', '-', 2.3, '转化概率模型 $p_1(x)$'),
        'uplift_highest': ('#7c3aed', '--', 2.0, 'T-Learner 增量模型 $p_1(x)-p_0(x)$'),
        'f0_lowest': ('#d97706', '-.', 2.0, '单特征规则（低 f0）'),
        'random_expected': ('#64748b', ':', 1.8, '随机选人（期望基准）'),
    }

    for key, (color, ls, lw, label) in styles.items():
        curve = summary['policies'][key]['cumulative_curve']
        xs = [pt['coverage_pct'] for pt in curve]
        ys = [pt['per_10k_selected'] for pt in curve]
        ax1.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, label=label)

    ax1.axvline(20, color='#dc2626', linestyle='--', linewidth=1.2, alpha=0.8)
    ax1.scatter([20, 20, 20, 20], [50.31, 48.68, 11.66, 5.84], color=['#1d4ed8', '#7c3aed', '#64748b', '#d97706'], zorder=5, s=36)
    ax1.annotate('20% 主名额:\n转化模型 +50.31\nT-Learner +48.68\n(差值 -1.63 跨零)', xy=(20, 50.31), xytext=(30, 62),
                 arrowprops=dict(arrowstyle='->', color='#1e293b', lw=1.0), fontsize=8.8,
                 bbox=dict(boxstyle='round,pad=0.35', facecolor='#eff6ff', edgecolor='#93c5fd'))
    ax1.annotate('低 f0 在 20% 仅 +5.84\n(低于随机，非单调失效)', xy=(20, 5.84), xytext=(27, -6),
                 arrowprops=dict(arrowstyle='->', color='#b45309', lw=1.0), fontsize=8.5, color='#92400e')

    ax1.set_xlabel('预算覆盖比例（Top K% 候选用户）', fontsize=10.5)
    ax1.set_ylabel('每万名被选用户平均转化差（人）', fontsize=10.5)
    ax1.set_title('A. 不同预算覆盖率下的单位名额增量效率', fontsize=11.5, fontweight='bold', pad=12)
    ax1.set_xlim(0, 102)
    ax1.set_ylim(-12, 130)
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(loc='upper right', fontsize=8.8)

    # Right subplot: Qini curves
    for key in ('conversion_highest', 'uplift_highest', 'f0_lowest'):
        color, ls, lw, label = styles[key]
        p_info = summary['policies'][key]
        q_pts = p_info['qini_curve']
        xs = [pt['coverage_pct'] for pt in q_pts]
        ys = [pt['qini'] for pt in q_pts]
        ax2.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, label=f"{label} (Qini={p_info['qini_above_random']:.1f})")

    rand_pts = summary['policies']['conversion_highest']['qini_curve']
    ax2.plot([pt['coverage_pct'] for pt in rand_pts], [pt['random_qini'] for pt in rand_pts],
             color='#64748b', linestyle=':', linewidth=1.8, label='随机对角基准 (Qini=0)')
    ax2.axvline(20, color='#dc2626', linestyle='--', linewidth=1.2, alpha=0.8, label='20% 预算约束线')

    ax2.set_xlabel('预算覆盖比例（Top K% 候选用户）', fontsize=10.5)
    ax2.set_ylabel('累计增量转化数 Q(k)（处理组口径）', fontsize=10.5)
    ax2.set_title('B. 全排序 Qini 曲线诊断（锁定模型后测试集评估）', fontsize=11.5, fontweight='bold', pad=12)
    ax2.set_xlim(0, 102)
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(loc='lower right', fontsize=8.8)

    fig.tight_layout()
    out = FIG_DIR / '02_policy_comparison_curves.png'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out


def plot_channel_sensitivity(summary):
    top20 = summary['policies']['conversion_highest']['decision_segments'][0]
    gap_pt = top20['per_10k_selected']
    gap_lo, gap_hi = top20['ci95_per_10k_selected']
    margin = 100.0
    low_cost = 200.0
    retain = 0.70

    prices = np.linspace(400, 6000, 200)
    auction_net = gap_pt * margin - prices
    auction_lo = gap_lo * margin - prices
    auction_hi = gap_hi * margin - prices
    low_channel_net = np.full_like(prices, gap_pt * margin * retain - low_cost)

    switch_price = low_cost + (1 - retain) * margin * gap_pt
    breakeven_price = margin * gap_pt

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.plot(prices, auction_net, color='#1d4ed8', linewidth=2.3, label='竞价渠道净贡献（点估计）')
    ax.fill_between(prices, auction_lo, auction_hi, color='#93c5fd', alpha=0.28, label='竞价渠道 95% 抽样置信带')
    ax.plot(prices, low_channel_net, color='#0d9488', linestyle='--', linewidth=2.2, label=f'低价备选渠道净贡献 (+{low_channel_net[0]:,.0f} 元/万人)')
    ax.axhline(0, color='#475569', linewidth=1.1, label='停投基准线 (0 元)')

    ax.axvline(switch_price, color='#d97706', linestyle=':', linewidth=1.8)
    ax.scatter([switch_price], [low_channel_net[0]], color='#d97706', s=55, zorder=5)
    ax.annotate(f'渠道切换点: {switch_price:,.0f} 元/万人\n(高于此报价优先试低价渠道)',
                xy=(switch_price, low_channel_net[0]), xytext=(switch_price + 320, low_channel_net[0] + 700),
                arrowprops=dict(arrowstyle='->', color='#b45309', lw=1.2), fontsize=9.2, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='#fef3c7', edgecolor='#f59e0b'))

    ax.axvline(breakeven_price, color='#dc2626', linestyle=':', linewidth=1.8)
    ax.scatter([breakeven_price], [0], color='#dc2626', s=55, zorder=5)
    ax.annotate(f'竞价打平上限: {breakeven_price:,.0f} 元/万人\n(95%下限保守门槛: {gap_lo*margin:,.0f} 元)',
                xy=(breakeven_price, 0), xytext=(breakeven_price - 1650, -1350),
                arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.2), fontsize=9.2, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='#fee2e2', edgecolor='#ef4444'))

    ax.scatter([1200], [gap_pt * margin - 1200], color='#1d4ed8', s=55, zorder=5)
    ax.annotate('基础情景 (1,200元)\n净贡献 +3,831元', xy=(1200, gap_pt * margin - 1200), xytext=(520, 2100),
                arrowprops=dict(arrowstyle='->', color='#1d4ed8', lw=1.1), fontsize=8.8)

    ax.set_xlabel('竞价渠道广告报价（元 / 万名被选用户）', fontsize=10.5)
    ax.set_ylabel('前 20% 人群模拟净贡献（元 / 万名被选用户）', fontsize=10.5)
    ax.set_title('前 20% 优先人群：竞价涨价敏感性与渠道切换阈值（假设单转化毛利=100元）', fontsize=11.5, fontweight='bold', pad=12)
    ax.set_xlim(400, 6000)
    ax.set_ylim(-2000, 6200)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper right', fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / '03_channel_switch_sensitivity.png'
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding='utf-8'))
    paths = [
        plot_marginal_cliff(summary),
        plot_policy_curves(summary),
        plot_channel_sensitivity(summary),
    ]
    for path in paths:
        print('Generated figure:', path.relative_to(PROJECT_ROOT).as_posix())


if __name__ == '__main__':
    main()
