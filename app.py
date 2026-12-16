import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = PROJECT_ROOT / "outputs/dashboard_summary.json"

st.set_page_config(
    page_title="广告增量评估与分层投放决策沙盘",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_summary() -> dict:
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def apply_preset(margin: int, auction_cost: int, low_cost: int, retention_pct: int):
    st.session_state["margin_cny"] = margin
    st.session_state["auction_cost_cny"] = auction_cost
    st.session_state["low_cost_cny"] = low_cost
    st.session_state["retention_pct"] = retention_pct


def calc_net(gap_tuple, margin: float, cost: float, retention: float = 1.0):
    pt, lo, hi = gap_tuple
    return (
        pt * margin * retention - cost,
        lo * margin * retention - cost,
        hi * margin * retention - cost,
    )


def recommend_action(auc_net, low_net):
    auc_pt, auc_lo, _ = auc_net
    low_pt, low_lo, _ = low_net
    best_pt = max(auc_pt, low_pt, 0.0)
    if best_pt == 0.0:
        return "暂停触达（不投放）", "error", "两种渠道点估计均为负收益，建议不安排投放预算。"
    if auc_pt >= low_pt:
        if auc_lo > 0:
            return "优先竞价渠道验证", "success", "竞价渠道净贡献最高，且 95% 区间下限稳健为正。"
        return "竞价渠道小规模试投", "warning", "竞价点估计为正，但 95% 区间下限跨零，需小流量验证。"
    if low_lo > 0:
        return "切换低价渠道验证", "info", "当前竞价报价已超过切换阈值，低价渠道净贡献更高且下限为正。"
    return "低价渠道谨慎小试", "warning", "低价渠道点估计微正，但 95% 置信区间仍跨零，暂不全面扩量。"


def norm_ppf(p: float) -> float:
    # Acklam rational approximation for standard normal quantile (no scipy dependency needed)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    q = math.sqrt(-2 * math.log(1 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)


def main():
    if not SUMMARY_PATH.exists():
        st.error("未找到预聚合结果 `outputs/dashboard_summary.json`，请先运行 `python scripts/export_dashboard_data.py`。")
        return

    summary = load_summary()

    # Initialize defaults matching docs/05_分段预算与投放决策.md
    defaults = {"margin_cny": 100, "auction_cost_cny": 1200, "low_cost_cny": 200, "retention_pct": 70}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown("### ⚙️ 经营情景参数沙盘")
        st.caption("调节下方外生财务假设，主界面分段盈亏与渠道建议将实时重算。")

        st.markdown("**一键载入报告预设情景：**")
        p_col1, p_col2, p_col3 = st.columns(3)
        p_col1.button("基础情景", use_container_width=True, on_click=apply_preset, args=(100, 1200, 200, 70))
        p_col2.button("竞价涨价", use_container_width=True, on_click=apply_preset, args=(100, 5500, 200, 70))
        p_col3.button("高毛利品", use_container_width=True, on_click=apply_preset, args=(600, 1200, 200, 70))

        st.divider()
        margin = float(st.slider(
            "单名新增转化用户贡献毛利（元）",
            min_value=20, max_value=800, step=10, key="margin_cny",
            help="已扣除商品与履约等其他变动成本，尚未扣本次广告费。",
        ))
        auction_cost = float(st.slider(
            "竞价渠道广告费（元 / 万名被选用户）",
            min_value=200, max_value=7000, step=50, key="auction_cost_cny",
            help="统一折算为每万名获得投放资格用户的渠道花费。",
        ))
        low_cost = float(st.slider(
            "备选低价渠道费用（元 / 万名被选用户）",
            min_value=50, max_value=1500, step=25, key="low_cost_cny",
        ))
        retention_pct = st.slider(
            "低价渠道转化差保留比例（%）",
            min_value=30, max_value=100, step=5, key="retention_pct",
        )
        retention = retention_pct / 100.0

        st.divider()
        with st.expander("📌 数据与统计口径边界说明", expanded=False):
            audit = summary["discovery_audit_300k"]
            st.markdown(
                f"- **数据源**：Criteo Uplift v2.1 公开实验基准（共抽取 **380 万**条互斥记录，终评为锁定的 **90 万**测试集）。\n"
                f"- **ITT 口径**：探索集可投放组实际曝光仅 **{audit['exposure_rate_in_eligible']:.2%}**，全程保留未曝光用户，评估「开放投放资格」效应。\n"
                f"- **事实与假设分离**：转化差与 95% 区间来自公开测试样本实际分组对比；毛利、报价与保留率均为情景参数，不代表真实线上 ROI。"
            )

    # ---------------- Header ----------------
    st.markdown("## 📊 预算约束下的广告增量评估与分层投放决策沙盘")
    st.caption(
        "**方法论主线**：原始 A/B 分组（ITT）提供无偏因果基准  ➔  模型仅负责给候选名单排序，效果由名单内实际转化差结算  ➔  拆出扩量新增人群与渠道切换阈值指导预算分配"
    )

    conv_segs = summary["policies"]["conversion_highest"]["decision_segments"]
    top20_seg = conv_segs[0]
    next30_seg = conv_segs[1]

    top20_gap = (top20_seg["per_10k_selected"], *top20_seg["ci95_per_10k_selected"])
    next30_gap = (next30_seg["per_10k_selected"], *next30_seg["ci95_per_10k_selected"])

    top20_auc = calc_net(top20_gap, margin, auction_cost, 1.0)
    top20_low = calc_net(top20_gap, margin, low_cost, retention)
    next30_auc = calc_net(next30_gap, margin, auction_cost, 1.0)
    next30_low = calc_net(next30_gap, margin, low_cost, retention)

    top20_act, top20_state, top20_reason = recommend_action(top20_auc, top20_low)
    next30_act, next30_state, next30_reason = recommend_action(next30_auc, next30_low)

    switch_pt = low_cost + (1.0 - retention) * margin * top20_gap[0]
    switch_lo = low_cost + (1.0 - retention) * margin * top20_gap[1]
    switch_hi = low_cost + (1.0 - retention) * margin * top20_gap[2]

    # ---------------- Top KPI Row ----------------
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        best_top20 = max(top20_auc[0], top20_low[0], 0.0)
        st.metric(
            label="前 20% 优先人群 (+50.31人/万人)",
            value=top20_act,
            delta=f"最优净贡献 {best_top20:+,.0f} 元/万人",
            delta_color="normal" if best_top20 > 0 else "off",
        )
        st.caption(top20_reason)
    with k2:
        best_next30 = max(next30_auc[0], next30_low[0])
        st.metric(
            label="扩量新增 20%~50% (+0.54人/万人)",
            value=next30_act,
            delta=f"竞价净贡献 {next30_auc[0]:+,.0f} 元/万人",
            delta_color="normal" if next30_auc[0] > 0 else "inverse",
        )
        st.caption(next30_reason)
    with k3:
        st.metric(
            label="前 20% 竞价打平广告费上限",
            value=f"{top20_gap[0] * margin:,.0f} 元/万人",
            delta=f"保守下限 {top20_gap[1] * margin:,.0f} 元 | 后段仅 {next30_gap[0] * margin:,.0f} 元",
            delta_color="off",
        )
        st.caption("转化差 × 单人毛利；报价高于上限则相对不投放亏损。")
    with k4:
        diff_to_switch = switch_pt - auction_cost
        st.metric(
            label="前 20% 竞价➔低价渠道切换阈值",
            value=f"{switch_pt:,.0f} 元/万人",
            delta=f"距切换线 {diff_to_switch:+,.0f} 元 (区间 {switch_lo:,.0f}~{switch_hi:,.0f})",
            delta_color="normal" if diff_to_switch >= 0 else "inverse",
        )
        st.caption("竞价超过此价格时，改投低价备选渠道净贡献更高。")

    st.divider()

    # =========================================================================
    # SCREEN 1: Marginal Cliff & Segment Financial Simulation
    # =========================================================================
    st.markdown("### 1️⃣ 分段边际增量断崖与渠道盈亏测算（回答：预算该不该从 20% 扩量到 50%？）")
    granularity = st.radio(
        "选择人群分段观测粒度：",
        options=["10% 十分位桶（直观观察 20% 后边际断崖）", "决策三段（前 20% vs 新增 20%~50% vs 尾部 50%~100%）", "5% 二十分位桶（细粒度分布）"],
        horizontal=True,
    )

    if granularity.startswith("10%"):
        buckets = summary["policies"]["conversion_highest"]["decile_segments"]
    elif granularity.startswith("决策"):
        buckets = conv_segs
    else:
        buckets = summary["policies"]["conversion_highest"]["ventile_segments"]

    col_s1_left, col_s1_right = st.columns([1.28, 1.0], gap="large")

    with col_s1_left:
        b_labels = [b["band_label"] for b in buckets]
        b_pts = [b["per_10k_selected"] for b in buckets]
        b_err_minus = [b["per_10k_selected"] - b["ci95_per_10k_selected"][0] for b in buckets]
        b_err_plus = [b["ci95_per_10k_selected"][1] - b["per_10k_selected"] for b in buckets]
        breakeven_gap_req = auction_cost / margin

        bar_colors = ["#2563eb" if b["end_pct"] <= 20 else "#94a3b8" for b in buckets]
        fig_cliff = go.Figure()
        fig_cliff.add_trace(
            go.Bar(
                x=b_labels,
                y=b_pts,
                marker_color=bar_colors,
                error_y=dict(type="data", symmetric=False, array=b_err_plus, arrayminus=b_err_minus, color="#1e293b", thickness=1.4, width=4),
                text=[f"{v:+.1f}" for v in b_pts],
                textposition="outside",
                name="组间实际转化差 (人/万人)",
                hovertemplate="排名段 %{x}<br>转化差: %{y:+.2f} 人/万人<extra></extra>",
            )
        )
        fig_cliff.add_hline(
            y=breakeven_gap_req,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"当前竞价打平所需转化差: {breakeven_gap_req:.1f} 人/万人",
            annotation_position="top right",
        )
        fig_cliff.add_hline(y=0, line_color="#475569", line_width=1)
        fig_cliff.update_layout(
            title="各独立排名段：每万名被选用户转化差（含 95% 抽样置信区间）",
            xaxis_title="按转化概率模型 p₁(x) 排序的互斥人群段",
            yaxis_title="组间转化差（人 / 万名被选用户）",
            height=410,
            margin=dict(l=20, r=20, t=48, b=30),
            showlegend=False,
        )
        st.plotly_chart(fig_cliff, use_container_width=True)
        st.caption("💡 十分位诊断提示：前 20% 整体均值为 +50.31 人/万人，但内部增量高度集中于 0~10%（+87.96），10%~20% 已回落至 +6.92，20% 之后各段全面贴近 0。这印证了报告结论：支持优先验证 20% 方案并拒绝扩至 50%，同时也说明 20% 未必是全局最优覆盖率（若名额可缩紧，前 10% 单位效率更高）。")

    with col_s1_right:
        price_grid = np.linspace(200, 6500, 160)
        auc_curve = top20_gap[0] * margin - price_grid
        auc_lo_curve = top20_gap[1] * margin - price_grid
        auc_hi_curve = top20_gap[2] * margin - price_grid
        low_line = np.full_like(price_grid, top20_low[0])

        fig_sens = go.Figure()
        fig_sens.add_trace(go.Scatter(
            x=np.concatenate([price_grid, price_grid[::-1]]),
            y=np.concatenate([auc_hi_curve, auc_lo_curve[::-1]]),
            fill="toself", fillcolor="rgba(37, 99, 235, 0.14)",
            line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip", name="竞价 95% 置信带",
        ))
        fig_sens.add_trace(go.Scatter(
            x=price_grid, y=auc_curve, mode="lines",
            line=dict(color="#2563eb", width=2.5), name="竞价渠道净贡献",
        ))
        fig_sens.add_trace(go.Scatter(
            x=price_grid, y=low_line, mode="lines",
            line=dict(color="#0d9488", width=2.2, dash="dash"),
            name=f"低价备选渠道 ({top20_low[0]:+,.0f} 元)",
        ))
        fig_sens.add_trace(go.Scatter(
            x=[auction_cost], y=[top20_auc[0]], mode="markers+text",
            marker=dict(color="#dc2626", size=11, symbol="diamond"),
            text=[f"当前竞价 ({auction_cost:,.0f}元)"], textposition="top center",
            name="当前设定位置",
        ))
        fig_sens.add_vline(x=switch_pt, line_dash="dot", line_color="#d97706",
                           annotation_text=f"换渠道点 {switch_pt:,.0f}元", annotation_position="bottom left")
        fig_sens.add_hline(y=0, line_color="#475569", line_width=1)
        fig_sens.update_layout(
            title="前 20% 优先人群：竞价涨价敏感性与换渠道拐点",
            xaxis_title="竞价渠道广告费报价（元 / 万名被选用户）",
            yaxis_title="模拟净贡献（元 / 万名被选用户）",
            height=410,
            margin=dict(l=20, r=20, t=48, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_sens, use_container_width=True)

    # Compact Decision Table
    fin_rows = []
    for seg_name, seg_obj, s_auc, s_low, act_str in [
        ("排名前 20%（18 万条）", top20_seg, top20_auc, top20_low, top20_act),
        ("新增 20%~50%（27 万条）", next30_seg, next30_auc, next30_low, next30_act),
        ("尾部 50%~100%（45 万条）", conv_segs[2],
         calc_net((conv_segs[2]["per_10k_selected"], *conv_segs[2]["ci95_per_10k_selected"]), margin, auction_cost, 1.0),
         calc_net((conv_segs[2]["per_10k_selected"], *conv_segs[2]["ci95_per_10k_selected"]), margin, low_cost, retention),
         recommend_action(
             calc_net((conv_segs[2]["per_10k_selected"], *conv_segs[2]["ci95_per_10k_selected"]), margin, auction_cost, 1.0),
             calc_net((conv_segs[2]["per_10k_selected"], *conv_segs[2]["ci95_per_10k_selected"]), margin, low_cost, retention),
         )[0]),
    ]:
        ci_g = seg_obj["ci95_per_10k_selected"]
        fin_rows.append({
            "互斥人群段": seg_name,
            "实际组间转化差 (95% CI)": f"{seg_obj['per_10k_selected']:+.2f} [{ci_g[0]:+.2f}, {ci_g[1]:+.2f}] 人/万人",
            "竞价打平上限": f"{seg_obj['per_10k_selected'] * margin:,.0f} 元/万人",
            "竞价净贡献 (95% CI)": f"{s_auc[0]:+,.0f} [{s_auc[1]:+,.0f}, {s_auc[2]:+,.0f}] 元",
            "低价渠道净贡献 (95% CI)": f"{s_low[0]:+,.0f} [{s_low[1]:+,.0f}, {s_low[2]:+,.0f}] 元",
            "当前情景决策": act_str,
        })
    st.dataframe(pd.DataFrame(fin_rows), use_container_width=True, hide_index=True)

    st.divider()

    # =========================================================================
    # SCREEN 2: 4-Policy Comparison & Qini Ranking Diagnostics
    # =========================================================================
    st.markdown("### 2️⃣ 四种选人策略同台对比与全排序诊断（回答：固定 20% 名额，为什么优先选单转化模型？）")
    curve_mode = st.radio(
        "选择策略评估视角：",
        options=["单位名额效率曲线（每万名被选用户转化差）", "全排序 Qini 曲线（模型锁定后诊断面积）", "累计总增量曲线（每万名候选池用户贡献）"],
        horizontal=True,
    )

    col_s2_left, col_s2_right = st.columns([1.45, 1.0], gap="large")

    palette = {
        "conversion_highest": ("#2563eb", "solid", "转化概率模型 p₁(x)"),
        "uplift_highest": ("#7c3aed", "dash", "T-Learner 增量模型 p₁(x)−p₀(x)"),
        "f0_lowest": ("#d97706", "dashdot", "单特征规则（低 f0）"),
        "random_expected": ("#64748b", "dot", "随机选人（期望基准）"),
    }

    with col_s2_left:
        fig_pol = go.Figure()
        if "Qini" in curve_mode:
            for key in ("conversion_highest", "uplift_highest", "f0_lowest"):
                color, dash, label = palette[key]
                p_obj = summary["policies"][key]
                q_pts = p_obj["qini_curve"]
                fig_pol.add_trace(go.Scatter(
                    x=[pt["coverage_pct"] for pt in q_pts],
                    y=[pt["qini"] for pt in q_pts],
                    mode="lines",
                    line=dict(color=color, width=2.5, dash=dash),
                    name=f"{label} (Qini={p_obj['qini_above_random']:.1f}, AUUC={p_obj['auuc_raw']:.1f})",
                ))
            r_pts = summary["policies"]["conversion_highest"]["qini_curve"]
            fig_pol.add_trace(go.Scatter(
                x=[pt["coverage_pct"] for pt in r_pts],
                y=[pt["random_qini"] for pt in r_pts],
                mode="lines", line=dict(color="#64748b", width=1.8, dash="dot"),
                name="随机对角线基准 (Qini=0)",
            ))
            y_title = "Qini 累计增量转化事件数 Q(k)"
        else:
            metric_key = "per_10k_selected" if "单位名额" in curve_mode else "per_10k_candidates"
            y_title = "每万名被选用户转化差（人）" if metric_key == "per_10k_selected" else "每万名候选用户累计增量转化（人）"
            for key, (color, dash, label) in palette.items():
                c_pts = summary["policies"][key]["cumulative_curve"]
                fig_pol.add_trace(go.Scatter(
                    x=[pt["coverage_pct"] for pt in c_pts],
                    y=[pt[metric_key] for pt in c_pts],
                    mode="lines",
                    line=dict(color=color, width=2.5, dash=dash),
                    name=label,
                ))

        fig_pol.add_vline(x=20, line_dash="dash", line_color="#dc2626",
                          annotation_text="20% 主预算名额约束", annotation_position="top right")
        fig_pol.update_layout(
            xaxis_title="预算覆盖率（Top K% 候选用户，共 90 万测试记录）",
            yaxis_title=y_title,
            height=420,
            margin=dict(l=20, r=20, t=30, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
            hovermode="x unified",
        )
        st.plotly_chart(fig_pol, use_container_width=True)

    with col_s2_right:
        contrasts = summary["test_meta_900k"]["contrasts_at_20pct"]
        train_meta = summary["training_meta_800k"]
        c_vs_r = contrasts["conversion_highest_minus_random_expected"]
        c_vs_f = contrasts["conversion_highest_minus_f0_lowest"]
        u_vs_c = contrasts["uplift_highest_minus_conversion_highest"]

        st.markdown("#### 🔍 20% 名额（18 万人）成对策略差值检验")
        st.caption("注：成对置信区间基于同一测试记录的行级残差作差合成，已精确保留两份名单重叠用户的协方差。")
        st.dataframe(
            pd.DataFrame([
                {
                    "成对策略比较": "转化模型 − 随机期望",
                    "差值 (人/万名被选)": f"{c_vs_r['per_10k_selected']:+.2f}",
                    "近似 95% 区间": f"[{c_vs_r['ci95_per_10k_selected'][0]:+.2f}, {c_vs_r['ci95_per_10k_selected'][1]:+.2f}]",
                    "统计判断": "显著更优",
                },
                {
                    "成对策略比较": "转化模型 − 低 f0 规则",
                    "差值 (人/万名被选)": f"{c_vs_f['per_10k_selected']:+.2f}",
                    "近似 95% 区间": f"[{c_vs_f['ci95_per_10k_selected'][0]:+.2f}, {c_vs_f['ci95_per_10k_selected'][1]:+.2f}]",
                    "统计判断": "显著更优",
                },
                {
                    "成对策略比较": "T-Learner − 转化模型",
                    "差值 (人/万名被选)": f"{u_vs_c['per_10k_selected']:+.2f}",
                    "近似 95% 区间": f"[{u_vs_c['ci95_per_10k_selected'][0]:+.2f}, {u_vs_c['ci95_per_10k_selected'][1]:+.2f}]",
                    "统计判断": "跨零无显著优势",
                },
            ]),
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            f"**核心建模洞察：**\n"
            f"1. **为何 T-Learner 未显额外优势？** 80 万训练集对照组（{train_meta['control_rows']:,} 人）仅有 "
            f"**{train_meta['control_positives']} 例**转化（0.164%），单独拟合 $p_0(x)$ 相对误差较大；验证集上两模型选人重叠达 "
            f"**{train_meta['validation_top20_overlap_ratio']:.2%}**。选单转化模型点估计略优且线上维护成本减半。\n"
            f"2. **单特征 `f0` 的非单调陷阱：** 低 `f0` 规则在 50% 覆盖率下可达 +21.83/万人，但缩紧至前 20% 时仅 **+5.84/万人**（高增量人群集中在 20%~50% 段的 +31.27），凸显多特征排序在紧预算下的必要性。"
        )

    st.divider()

    # =========================================================================
    # SCREEN 3: Online A/B/C Experiment Design & Prior-Based Sample Size Tool
    # =========================================================================
    st.markdown("### 3️⃣ 线上 A/B/C 三组利润验证方案与企业先导样本量估算器（回答：交付后如何线上验收？）")
    col_s3_left, col_s3_right = st.columns([1.15, 1.0], gap="large")

    with col_s3_left:
        st.markdown("#### 🧪 1:1:1 随机分流与主指标口径切换")
        st.markdown(
            "企业需用自有稳定用户 ID 与投放前特征重建并锁定转化概率模型，先随机切分三组，再在组内执行 20% 名额筛选（固定相同渠道、出价与频次上限）："
        )
        st.dataframe(
            pd.DataFrame([
                {"实验组": "A 空白对照组 (1/3)", "执行动作": "全组排除本次广告（保留常规运营）", "回答的核心经营问题": "提供自然转化与自然毛利基准"},
                {"实验组": "B 随机投放组 (1/3)", "执行动作": "组内随机抽取 20% 开放竞价资格", "回答的核心经营问题": "普通投放相对不投能否创造正净贡献 (B − A)"},
                {"实验组": "C 模型投放组 (1/3)", "执行动作": "组内按模型选前 20% 开放同等资格", "回答的核心经营问题": "同等 20% 名额下换选人方式是否值得 (C − B)"},
            ]),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown(
            "**线上结算主指标（从离线『每万被选用户』切换为『全组策略口径』）：**\n"
            "$$\\text{每名入组用户净贡献} = \\frac{\\sum \\text{该组全部入组用户订单贡献毛利} - \\text{该组实际广告花费}}{\\text{该组全部入组人数（含未选中及未曝光者）}}$$\n"
            "- **双重上线判据**：需同时满足 **① `C − A` 的 95% 区间下限 > 0**（模型投放整体赚钱）且 **② `C − B` 的 95% 区间下限 > 模型维护切换门槛**，同时投诉率与预算超支护栏正常，方可推广 20% 策略。"
        )

    with col_s3_right:
        st.markdown("#### 📐 企业先导数据样本量估算器（净贡献连续指标）")
        st.caption(
            "遵循《03_线上验证实验方案》准则：不使用 Criteo 匿名转化率硬填线上人数；请代入企业自身 14 天结算窗口历史先导数据的净贡献标准差与目标门槛估算。"
        )
        c_in1, c_in2 = st.columns(2)
        with c_in1:
            sigma_net = st.number_input(
                "先导每入组用户净贡献标准差 σ（元）",
                min_value=1.0, max_value=500.0, value=18.0, step=1.0,
                help="来自企业历史订单毛利扣费后的用户级标准差（若账单为组级，需结合投放批次估计方差）。",
            )
            single_power = st.selectbox(
                "单项主比较目标统计功效 (1−β)",
                options=[0.90, 0.85, 0.80],
                index=0,
                format_func=lambda x: f"{x:.0%} (两项同时通过联合功效下界 ≥ {max(0.0, 1 - 2*(1-x)):.0%})",
            )
        with c_in2:
            mde_cb = st.number_input(
                "C−B 最小可检测净收益差 MDE（元/入组人）",
                min_value=0.05, max_value=20.0, value=0.45, step=0.05,
                help="注意是分摊到全组每名入组用户的净收益差；0.45元/入组人相当于被选中的20%人群每万人多贡献 22,500 元。",
            )
            daily_eligible = st.number_input(
                "日均可入组候选活跃用户数（人/天）",
                min_value=5000, max_value=5_000_000, value=60000, step=5000,
            )

        z_alpha = norm_ppf(1 - 0.05 / 2)  # 双侧 α = 0.05
        z_beta = norm_ppf(single_power)
        n_per_group = math.ceil(2 * ((z_alpha + z_beta) * sigma_net / mde_cb) ** 2)
        total_n = n_per_group * 3
        recruit_days = math.ceil(total_n / daily_eligible)

        r1, r2, r3 = st.columns(3)
        r1.metric("单组最小入组样本", f"{n_per_group:,} 人")
        r2.metric("A/B/C 三组总样本", f"{total_n:,} 人")
        r3.metric("预计实验总周期", f"{recruit_days + 14} 天", delta=f"招募 {recruit_days} 天 + 14 天结算窗", delta_color="off")
        st.caption(
            f"计算口径：双侧 $\\alpha=0.05$，单项功效 {single_power:.0%}（由 Bonferroni 不等式保证 `C−A` 与 `C−B` 同时检出的联合功效下界为 **{1 - 2*(1-single_power):.0%}**），观测窗口按入组后 14 天订单与退款成熟期锁定。"
        )


if __name__ == "__main__":
    main()
