WITH bb_agg AS (
    SELECT
        SK_ID_BUREAU,
        AVG(CASE WHEN STATUS IN ('1', '2', '3', '4', '5') THEN 1.0 ELSE 0.0 END) AS bb_dpd_share,
        MAX(CASE WHEN STATUS IN ('1', '2', '3', '4', '5') THEN CAST(STATUS AS INTEGER) ELSE 0 END) AS bb_max_dpd,
        MAX(CASE WHEN MONTHS_BALANCE >= -6 AND STATUS IN ('1', '2', '3', '4', '5') THEN CAST(STATUS AS INTEGER) ELSE 0 END) AS bb_max_dpd_6m,
        MAX(CASE WHEN MONTHS_BALANCE >= -12 AND STATUS IN ('1', '2', '3', '4', '5') THEN CAST(STATUS AS INTEGER) ELSE 0 END) AS bb_max_dpd_12m
    FROM {bb_table}
    GROUP BY SK_ID_BUREAU
),
bureau_agg AS (
    SELECT
        b.SK_ID_CURR,
        COUNT(*) AS bureau_loan_count,
        SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS bureau_active_count,
        SUM(CASE WHEN b.CREDIT_DAY_OVERDUE > 0 THEN 1 ELSE 0 END) AS bureau_overdue_count,
        SUM(COALESCE(b.AMT_CREDIT_SUM_DEBT, 0)) / NULLIF(SUM(COALESCE(b.AMT_CREDIT_SUM, 0)), 0) AS bureau_debt_utilization,
        MAX(b.DAYS_CREDIT) AS days_since_last_bureau_credit,
        MIN(b.DAYS_CREDIT) AS bureau_credit_history_days,
        -- Existing Monthly Obligation Proxy from active bureau debt (~3.5% monthly service rate)
        SUM(CASE WHEN b.CREDIT_ACTIVE = 'Active' THEN COALESCE(b.AMT_CREDIT_SUM_DEBT, 0) * 0.035 ELSE 0.0 END) AS bureau_monthly_obligation_proxy,
        -- Bureau Balance rolled up to Customer level
        AVG(bb.bb_dpd_share) AS bb_avg_dpd_share,
        MAX(bb.bb_max_dpd) AS bb_worst_dpd_lifetime,
        MAX(bb.bb_max_dpd_6m) AS bb_worst_dpd_6m,
        MAX(bb.bb_max_dpd_12m) AS bb_worst_dpd_12m
    FROM {bureau_table} b
    LEFT JOIN bb_agg bb ON b.SK_ID_BUREAU = bb.SK_ID_BUREAU
    {where_clause}
    GROUP BY b.SK_ID_CURR
),
prev_agg AS (
    SELECT
        SK_ID_CURR,
        COUNT(*) AS prev_app_count,
        SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(*), 0) AS prev_refusal_rate,
        SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END) AS prev_approved_count,
        AVG(AMT_APPLICATION / NULLIF(AMT_CREDIT, 0)) AS prev_app_to_credit_ratio,
        -- Application Velocity (90d & 365d windows) & Recency of Refusal
        SUM(CASE WHEN DAYS_DECISION >= -90 THEN 1 ELSE 0 END) AS prev_app_90d_count,
        SUM(CASE WHEN DAYS_DECISION >= -365 THEN 1 ELSE 0 END) AS prev_app_365d_count,
        MAX(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN DAYS_DECISION ELSE NULL END) AS days_since_last_refusal
    FROM {prev_table}
    {where_clause}
    GROUP BY SK_ID_CURR
),
inst_agg AS (
    SELECT
        SK_ID_CURR,
        AVG(GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0)) AS inst_mean_days_late,
        MAX(GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0)) AS inst_max_days_late,
        SUM(CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1 ELSE 0 END) * 1.0 / NULLIF(COUNT(*), 0) AS inst_late_payment_share,
        AVG(AMT_PAYMENT / NULLIF(AMT_INSTALMENT, 0)) AS inst_payment_shortfall_ratio,
        -- Recency (Last 12 Months) Installment Behavior
        AVG(CASE WHEN DAYS_INSTALMENT >= -365 THEN GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0) ELSE NULL END) AS inst_12m_mean_days_late,
        SUM(CASE WHEN DAYS_INSTALMENT >= -365 AND DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1 ELSE 0 END) * 1.0 /
            NULLIF(SUM(CASE WHEN DAYS_INSTALMENT >= -365 THEN 1 ELSE 0 END), 0) AS inst_12m_late_share,
        AVG(CASE WHEN DAYS_INSTALMENT >= -365 THEN AMT_PAYMENT / NULLIF(AMT_INSTALMENT, 0) ELSE NULL END) AS inst_12m_payment_shortfall_ratio
    FROM {inst_table}
    {where_clause}
    GROUP BY SK_ID_CURR
),
pos_agg AS (
    SELECT
        SK_ID_CURR,
        MAX(SK_DPD) AS pos_max_dpd,
        SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Completed' THEN 1 ELSE 0 END) AS pos_completed_count
    FROM {pos_table}
    {where_clause}
    GROUP BY SK_ID_CURR
),
cc_agg AS (
    SELECT
        SK_ID_CURR,
        AVG(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)) AS cc_utilization,
        SUM(COALESCE(CNT_DRAWINGS_ATM_CURRENT, 0)) * 1.0 / NULLIF(SUM(COALESCE(CNT_DRAWINGS_CURRENT, 0)), 0) AS cc_cash_drawing_share,
        -- Existing Monthly Obligation Proxy from active credit card balance (~5% minimum payment)
        AVG(CASE WHEN AMT_BALANCE > 0 THEN AMT_BALANCE * 0.05 ELSE 0.0 END) AS cc_monthly_obligation_proxy
    FROM {cc_table}
    {where_clause}
    GROUP BY SK_ID_CURR
)
SELECT
    app.SK_ID_CURR,
    b.bureau_loan_count, b.bureau_active_count, b.bureau_overdue_count,
    b.bureau_debt_utilization, b.days_since_last_bureau_credit, b.bureau_credit_history_days,
    b.bb_avg_dpd_share, b.bb_worst_dpd_lifetime, b.bb_worst_dpd_6m, b.bb_worst_dpd_12m,
    p.prev_app_count, p.prev_refusal_rate, p.prev_approved_count, p.prev_app_to_credit_ratio,
    p.prev_app_90d_count, p.prev_app_365d_count, p.days_since_last_refusal,
    i.inst_mean_days_late, i.inst_max_days_late, i.inst_late_payment_share, i.inst_payment_shortfall_ratio,
    i.inst_12m_mean_days_late, i.inst_12m_late_share, i.inst_12m_payment_shortfall_ratio,
    -- Trend Ratio: Recent 12m delinquency vs Lifetime delinquency (>1.0 means deteriorating repayment behavior)
    (COALESCE(i.inst_12m_late_share, 0.0) + 0.01) / (COALESCE(i.inst_late_payment_share, 0.0) + 0.01) AS inst_recent_to_lifetime_late_ratio,
    pos.pos_max_dpd, pos.pos_completed_count,
    cc.cc_utilization, cc.cc_cash_drawing_share,
    -- Total Existing Monthly Debt Obligation Proxy (for True FOIR calculation at request-time)
    (COALESCE(b.bureau_monthly_obligation_proxy, 0.0) + COALESCE(cc.cc_monthly_obligation_proxy, 0.0)) AS existing_monthly_obligation_proxy,
    -- Thin-File / New-to-Credit signal: how many history sources exist across all 5 relational groups
    (CASE WHEN b.bureau_loan_count IS NOT NULL THEN 1 ELSE 0 END +
     CASE WHEN p.prev_app_count IS NOT NULL THEN 1 ELSE 0 END +
     CASE WHEN i.inst_mean_days_late IS NOT NULL THEN 1 ELSE 0 END +
     CASE WHEN pos.pos_max_dpd IS NOT NULL THEN 1 ELSE 0 END +
     CASE WHEN cc.cc_utilization IS NOT NULL THEN 1 ELSE 0 END) AS n_history_sources
FROM {app_table} app
LEFT JOIN bureau_agg b ON app.SK_ID_CURR = b.SK_ID_CURR
LEFT JOIN prev_agg p ON app.SK_ID_CURR = p.SK_ID_CURR
LEFT JOIN inst_agg i ON app.SK_ID_CURR = i.SK_ID_CURR
LEFT JOIN pos_agg pos ON app.SK_ID_CURR = pos.SK_ID_CURR
LEFT JOIN cc_agg cc ON app.SK_ID_CURR = cc.SK_ID_CURR
{where_clause}