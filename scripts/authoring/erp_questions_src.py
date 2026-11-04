"""Source of eval/erp_questions.jsonl (hand-authored; regenerate with
`python scripts/authoring/erp_questions_src.py`). Gold tables are NOT stored here:
ErpLoader always re-extracts them from gold SQL."""

import json
from pathlib import Path

RD = "'2026-06-30'"  # reporting date (rule: reporting_date)
REP = "reporting_date#as-of-date-for-all-reports"

Q = [
    # ---------------- one table (20)
    (
        "erp-001",
        "How many active customers are there?",
        "SELECT COUNT(*) FROM cust_mst WHERE stat_cd = 'A'",
        [],
        False,
    ),
    (
        "erp-002",
        "Which customers are new customers? Give their ids and names.",
        f"SELECT cust_id, cust_nm FROM cust_mst WHERE open_dt > date({RD}, '-90 days') AND open_dt <= {RD}",
        ["new_customers#definition", REP],
        False,
    ),
    (
        "erp-003",
        "How many sales orders placed in 2025 were cancelled?",
        "SELECT COUNT(*) FROM so_hdr WHERE stat_cd = 'X' AND ord_dt BETWEEN '2025-01-01' AND '2025-12-31'",
        [],
        False,
    ),
    (
        "erp-004",
        "What is the total open balance of all overdue invoices?",
        f"SELECT SUM(bal_amt) FROM ar_inv_hdr WHERE bal_amt > 0 AND due_dt < {RD} AND stat_cd <> 'V'",
        ["overdue_and_aging#overdue-definition", REP],
        False,
    ),
    (
        "erp-005",
        "How many items have been discontinued?",
        "SELECT COUNT(*) FROM inv_mst WHERE stat_cd = 'D'",
        [],
        False,
    ),
    (
        "erp-006",
        "List the item numbers and descriptions of the 10 items with the highest list price.",
        "SELECT item_cd, item_desc FROM inv_mst ORDER BY list_prc DESC, item_id LIMIT 10",
        [],
        False,
    ),
    (
        "erp-007",
        "How many purchase orders are still open?",
        "SELECT COUNT(*) FROM po_hdr WHERE stat_cd = 'O'",
        [],
        False,
    ),
    (
        "erp-008",
        "What is the average freight charged per shipment for each carrier code?",
        "SELECT carrier_cd, AVG(frt_amt) FROM shp_hdr GROUP BY carrier_cd",
        [],
        False,
    ),
    (
        "erp-009",
        "How many urgent service orders are still open?",
        "SELECT COUNT(*) FROM svc_ord WHERE prio = 1 AND stat_cd = 'O'",
        [],
        False,
    ),
    (
        "erp-010",
        "Which warehouse codes are located in Texas?",
        "SELECT whse_cd FROM whse_mst WHERE st_cd = 'TX'",
        [],
        False,
    ),
    (
        "erp-011",
        "How many customer payments were received by wire transfer?",
        "SELECT COUNT(*) FROM ar_pmt WHERE pmt_meth_cd = 'WIRE'",
        [],
        False,
    ),
    (
        "erp-012",
        "How many return authorizations were rejected?",
        "SELECT COUNT(*) FROM rma_hdr WHERE stat_cd = 'X'",
        [],
        False,
    ),
    (
        "erp-013",
        "How many active employees are in department SVC?",
        "SELECT COUNT(*) FROM emp_mst WHERE dept_cd = 'SVC' AND stat_cd = 'A'",
        [],
        False,
    ),
    (
        "erp-014",
        "How many high-value orders were placed in 2026?",
        "SELECT COUNT(*) FROM so_hdr WHERE tot_amt > 10000 AND ord_dt >= '2026-01-01' AND stat_cd <> 'X'",
        ["high_value_orders#definition", "order_status_rules#revenue-reporting"],
        False,
    ),
    (
        "erp-015",
        "How many invoices have been voided?",
        "SELECT COUNT(*) FROM ar_inv_hdr WHERE stat_cd = 'V'",
        [],
        False,
    ),
    (
        "erp-016",
        "How many urgent service orders breached the service SLA?",
        "SELECT COUNT(*) FROM svc_ord WHERE prio = 1 AND close_dt IS NOT NULL AND julianday(close_dt) - julianday(open_dt) > 2",
        ["service_sla#response-targets", "service_sla#breach"],
        False,
    ),
    (
        "erp-017",
        "What is the overall line fill rate on sales orders?",
        "SELECT SUM(qty_shp) * 1.0 / SUM(qty_ord) FROM so_line",
        ["fill_rate_backorders#fill-rate"],
        False,
    ),
    (
        "erp-018",
        "How many shipments were customer pickups?",
        "SELECT COUNT(*) FROM shp_hdr WHERE carrier_cd = 'WILL'",
        ["freight_policy#customer-pickup"],
        False,
    ),
    (
        "erp-019",
        "List the account numbers and descriptions of all revenue accounts.",
        "SELECT acct_no, acct_desc FROM gl_acct WHERE acct_typ = 'R'",
        [],
        False,
    ),
    (
        "erp-020",
        "How many purchase order lines received less than was ordered?",
        "SELECT COUNT(*) FROM po_line WHERE qty_rcv < qty_ord",
        [],
        False,
    ),
    # ---------------- two tables (25)
    (
        "erp-021",
        "Which customers have overdue invoices? Give customer ids and names.",
        f"SELECT DISTINCT c.cust_id, c.cust_nm FROM cust_mst c JOIN ar_inv_hdr i ON i.cust_id = c.cust_id WHERE i.bal_amt > 0 AND i.due_dt < {RD} AND i.stat_cd <> 'V'",
        ["overdue_and_aging#overdue-definition", REP],
        False,
    ),
    (
        "erp-022",
        "What were total invoiced sales in 2025 for each customer tier code?",
        "SELECT c.cust_tier_cd, SUM(i.inv_amt) FROM ar_inv_hdr i JOIN cust_mst c ON c.cust_id = i.cust_id WHERE i.inv_dt BETWEEN '2025-01-01' AND '2025-12-31' AND i.stat_cd <> 'V' GROUP BY c.cust_tier_cd",
        ["void_invoices#exclusion"],
        False,
    ),
    (
        "erp-023",
        "Which items need reordering at warehouse CHI? Give item numbers.",
        "SELECT m.item_cd FROM inv_loc l JOIN inv_mst m ON m.item_id = l.item_id WHERE l.whse_cd = 'CHI' AND l.qty_oh - l.qty_alloc <= l.reorder_pt AND m.stat_cd <> 'D'",
        ["inventory_reorder#reorder-trigger", "inventory_reorder#discontinued-items"],
        False,
    ),
    (
        "erp-024",
        "What is the inventory value of each warehouse code?",
        "SELECT l.whse_cd, SUM(l.qty_oh * m.std_cost) FROM inv_loc l JOIN inv_mst m ON m.item_id = l.item_id GROUP BY l.whse_cd",
        ["inventory_valuation#method"],
        False,
    ),
    (
        "erp-025",
        "How many late shipments did each carrier code have?",
        "SELECT s.carrier_cd, COUNT(*) FROM shp_hdr s JOIN so_hdr o ON o.so_id = s.so_id WHERE s.ship_dt > o.req_dt GROUP BY s.carrier_cd",
        ["on_time_shipping#late-shipment"],
        False,
    ),
    (
        "erp-026",
        "How many orders were placed in each sales territory code?",
        "SELECT c.terr_cd, COUNT(*) FROM so_hdr o JOIN cust_mst c ON c.cust_id = o.cust_id WHERE o.stat_cd <> 'X' GROUP BY c.terr_cd",
        ["order_status_rules#revenue-reporting"],
        False,
    ),
    (
        "erp-027",
        "Which customers are currently on credit hold? Give ids and names.",
        "SELECT DISTINCT c.cust_id, c.cust_nm FROM cust_hold h JOIN cust_mst c ON c.cust_id = h.cust_id WHERE h.hold_typ = 'CR' AND h.rel_dt IS NULL",
        ["credit_policy#credit-hold"],
        False,
    ),
    (
        "erp-028",
        "How many returns were there for each return reason description?",
        "SELECT r.rsn_desc, COUNT(*) FROM rma_hdr h JOIN rma_rsn r ON r.rsn_cd = h.rsn_cd GROUP BY r.rsn_desc",
        [],
        False,
    ),
    (
        "erp-029",
        "What is the total gross margin on shipped lines for items in product group VAL?",
        "SELECT SUM((l.unit_prc - m.std_cost) * l.qty_shp) FROM so_line l JOIN inv_mst m ON m.item_id = l.item_id WHERE m.prod_grp_cd = 'VAL'",
        ["gross_margin#line-margin"],
        False,
    ),
    (
        "erp-030",
        "Which payments were applied to invoice 100? Give the payment id, payment date and amount applied.",
        "SELECT p.pmt_id, p.pmt_dt, a.appl_amt FROM ar_pmt_appl a JOIN ar_pmt p ON p.pmt_id = a.pmt_id WHERE a.inv_id = 100",
        ["collections_and_writeoffs#payment-application"],
        True,
    ),
    (
        "erp-031",
        "Which Gold-tier customers have more than 5 open invoices? Give ids and names.",
        "SELECT c.cust_id, c.cust_nm FROM cust_mst c JOIN ar_inv_hdr i ON i.cust_id = c.cust_id WHERE c.cust_tier_cd = 'GLD' AND i.stat_cd = 'O' GROUP BY c.cust_id, c.cust_nm HAVING COUNT(*) > 5",
        [],
        False,
    ),
    (
        "erp-032",
        "How many open purchase orders does each vendor have? Show vendor names.",
        "SELECT v.vend_nm, COUNT(*) FROM po_hdr p JOIN vend_mst v ON v.vend_id = p.vend_id WHERE p.stat_cd = 'O' GROUP BY v.vend_nm",
        [],
        False,
    ),
    (
        "erp-033",
        "How many purchase order lines are late?",
        f"SELECT COUNT(*) FROM po_line l JOIN po_hdr h ON h.po_id = l.po_id WHERE h.stat_cd = 'O' AND h.exp_dt < {RD} AND l.qty_rcv < l.qty_ord",
        ["late_purchase_orders#definition", REP],
        False,
    ),
    (
        "erp-034",
        "How many labor hours has each technician logged? Show technician last names.",
        "SELECT e.last_nm, SUM(s.hrs) FROM svc_labor s JOIN emp_mst e ON e.emp_id = s.tech_id GROUP BY e.emp_id, e.last_nm",
        ["technician_utilization#labor-hours"],
        False,
    ),
    (
        "erp-035",
        "How many service orders were covered by a premium service contract?",
        "SELECT COUNT(DISTINCT o.svc_id) FROM svc_ord o JOIN svc_contract c ON c.cust_id = o.cust_id AND o.open_dt BETWEEN c.start_dt AND c.end_dt WHERE c.lvl_cd = 'PRM'",
        ["service_contract_coverage#covered-service"],
        False,
    ),
    (
        "erp-036",
        "Which customers belong to buying group GOV? Give customer names.",
        "SELECT c.cust_nm FROM cust_grp_xref x JOIN cust_mst c ON c.cust_id = x.cust_id WHERE x.grp_cd = 'GOV'",
        ["buying_groups#membership"],
        True,
    ),
    (
        "erp-037",
        "How many distinct items are supplied by inactive vendors?",
        "SELECT COUNT(DISTINCT x.item_id) FROM item_vend_xref x JOIN vend_mst v ON v.vend_id = x.vend_id WHERE v.stat_cd = 'I'",
        ["vendor_status#inactive-vendors"],
        True,
    ),
    (
        "erp-038",
        "How many shipments were charged freight even though the order qualified for free freight?",
        "SELECT COUNT(*) FROM shp_hdr s JOIN so_hdr o ON o.so_id = s.so_id WHERE o.tot_amt > 1000 AND s.frt_amt > 0",
        ["freight_policy#free-freight"],
        False,
    ),
    (
        "erp-039",
        "Which customers are over their credit limit? Give ids and names.",
        "SELECT c.cust_id, c.cust_nm FROM cust_mst c JOIN ar_inv_hdr i ON i.cust_id = c.cust_id WHERE i.bal_amt > 0 GROUP BY c.cust_id, c.cust_nm, c.credit_lmt HAVING SUM(i.bal_amt) > c.credit_lmt",
        ["credit_policy#credit-limit"],
        False,
    ),
    (
        "erp-040",
        "How many journal entries were posted in fiscal year 2026?",
        "SELECT COUNT(*) FROM gl_jrnl_hdr j JOIN gl_period p ON p.per_id = j.per_id WHERE p.fisc_yr = 2026",
        ["fiscal_calendar#fiscal-year"],
        False,
    ),
    (
        "erp-041",
        "How many dormant customers do we have?",
        f"SELECT COUNT(*) FROM cust_mst c WHERE c.stat_cd = 'A' AND NOT EXISTS (SELECT 1 FROM so_hdr o WHERE o.cust_id = c.cust_id AND o.stat_cd <> 'X' AND o.ord_dt > date({RD}, '-365 days'))",
        ["dormant_customers#definition", REP],
        False,
    ),
    (
        "erp-042",
        "What is the total open balance of invoices that have a pending payment extension request?",
        "SELECT SUM(i.bal_amt) FROM ar_pmt_ext e JOIN ar_inv_hdr i ON i.inv_id = e.inv_id WHERE e.appr_flg = 'P'",
        ["payment_extension_policy#limits"],
        False,
    ),
    (
        "erp-043",
        "Which sales territories are in the Midwest region? Give territory names.",
        "SELECT t.terr_nm FROM terr_mst t JOIN region_mst r ON r.region_cd = t.region_cd WHERE r.region_nm = 'Midwest'",
        ["territory_reporting#rollup"],
        False,
    ),
    (
        "erp-044",
        "Which item had the most units returned? Give its description.",
        "SELECT m.item_desc FROM rma_line r JOIN inv_mst m ON m.item_id = r.item_id GROUP BY m.item_id, m.item_desc ORDER BY SUM(r.qty) DESC LIMIT 1",
        [],
        False,
    ),
    (
        "erp-045",
        "Which sales reps are on the Senior commission plan? Give rep ids and quotas.",
        "SELECT s.rep_id, s.quota_amt FROM sls_rep s JOIN comm_plan p ON p.comm_plan_cd = s.comm_plan_cd WHERE p.plan_desc = 'Senior plan'",
        [],
        False,
    ),
    # ---------------- three or more tables (15)
    (
        "erp-046",
        "Which customers with overdue invoices qualify for a payment extension? Give ids and names.",
        f"SELECT DISTINCT c.cust_id, c.cust_nm FROM cust_mst c JOIN cust_tier t ON t.cust_tier_cd = c.cust_tier_cd JOIN ar_inv_hdr i ON i.cust_id = c.cust_id "
        f"WHERE i.bal_amt > 0 AND i.due_dt < {RD} AND i.stat_cd <> 'V' AND t.tier_desc IN ('Gold', 'Silver') AND c.open_dt <= date({RD}, '-2 years') "
        f"AND (SELECT COUNT(*) FROM ar_pmt_ext e JOIN ar_inv_hdr i2 ON i2.inv_id = e.inv_id WHERE i2.cust_id = c.cust_id AND e.appr_flg = 'Y' AND e.req_dt > date({RD}, '-12 months')) < 2",
        [
            "payment_extension_policy#eligibility",
            "payment_extension_policy#limits",
            "overdue_and_aging#overdue-definition",
            REP,
        ],
        False,
    ),
    (
        "erp-047",
        "What base-rate commission did each sales rep earn in fiscal year 2026? Give rep ids.",
        "SELECT x.rep_id, SUM(i.inv_amt * x.pct_split / 100.0 * p.base_pct / 100.0) FROM ar_inv_hdr i JOIN cust_rep_xref x ON x.cust_id = i.cust_id "
        "JOIN sls_rep s ON s.rep_id = x.rep_id JOIN comm_plan p ON p.comm_plan_cd = s.comm_plan_cd WHERE i.inv_dt BETWEEN '2025-07-01' AND '2026-06-30' AND i.stat_cd <> 'V' GROUP BY x.rep_id",
        [
            "sales_rep_commission#commission-base",
            "sales_rep_commission#rates",
            "fiscal_calendar#fiscal-year",
            "void_invoices#exclusion",
        ],
        True,
    ),
    (
        "erp-048",
        "Who is the primary vendor for item HYD-10001?",
        "SELECT v.vend_nm FROM inv_mst m JOIN item_vend_xref x ON x.item_id = m.item_id JOIN vend_mst v ON v.vend_id = x.vend_id WHERE m.item_cd = 'HYD-10001' AND x.pri_flg = 'Y'",
        ["preferred_vendor#primary-vendor"],
        True,
    ),
    (
        "erp-049",
        "How many customers is each sales rep assigned to? Show the rep's first and last name.",
        "SELECT e.first_nm, e.last_nm, COUNT(DISTINCT x.cust_id) FROM cust_rep_xref x JOIN sls_rep s ON s.rep_id = x.rep_id JOIN emp_mst e ON e.emp_id = s.emp_id GROUP BY s.rep_id, e.first_nm, e.last_nm",
        ["sales_rep_commission#commission-base"],
        True,
    ),
    (
        "erp-050",
        "What were invoiced sales by region name in fiscal year 2026?",
        "SELECT r.region_nm, SUM(i.inv_amt) FROM ar_inv_hdr i JOIN cust_mst c ON c.cust_id = i.cust_id JOIN terr_mst t ON t.terr_cd = c.terr_cd JOIN region_mst r ON r.region_cd = t.region_cd "
        "WHERE i.inv_dt BETWEEN '2025-07-01' AND '2026-06-30' AND i.stat_cd <> 'V' GROUP BY r.region_nm",
        ["territory_reporting#rollup", "fiscal_calendar#fiscal-year", "void_invoices#exclusion"],
        False,
    ),
    (
        "erp-051",
        "Which items need reordering at warehouse DAL, and who is their primary vendor? Give item numbers and vendor names.",
        "SELECT m.item_cd, v.vend_nm FROM inv_loc l JOIN inv_mst m ON m.item_id = l.item_id JOIN item_vend_xref x ON x.item_id = m.item_id AND x.pri_flg = 'Y' JOIN vend_mst v ON v.vend_id = x.vend_id "
        "WHERE l.whse_cd = 'DAL' AND l.qty_oh - l.qty_alloc <= l.reorder_pt AND m.stat_cd <> 'D'",
        [
            "inventory_reorder#reorder-trigger",
            "inventory_reorder#order-from-the-primary-vendor",
            "inventory_reorder#discontinued-items",
        ],
        True,
    ),
    (
        "erp-052",
        "On average, how many days after the invoice date do Platinum customers pay?",
        "SELECT AVG(julianday(p.pmt_dt) - julianday(i.inv_dt)) FROM ar_pmt p JOIN ar_pmt_appl a ON a.pmt_id = p.pmt_id JOIN ar_inv_hdr i ON i.inv_id = a.inv_id JOIN cust_mst c ON c.cust_id = i.cust_id WHERE c.cust_tier_cd = 'PLT'",
        ["collections_and_writeoffs#payment-application"],
        True,
    ),
    (
        "erp-053",
        "How many returns were late returns?",
        "SELECT COUNT(*) FROM rma_hdr h JOIN ar_inv_hdr i ON i.inv_id = h.inv_id JOIN cust_mst c ON c.cust_id = h.cust_id WHERE julianday(h.rma_dt) - julianday(i.inv_dt) > CASE WHEN c.cust_tier_cd = 'PLT' THEN 90 ELSE 30 END",
        [
            "return_window#standard-window",
            "return_window#platinum-window",
            "return_window#late-returns",
        ],
        False,
    ),
    (
        "erp-054",
        "What was each sales rep's quota attainment in fiscal year 2026? Give rep ids.",
        "SELECT s.rep_id, SUM(i.inv_amt * x.pct_split / 100.0) / s.quota_amt FROM ar_inv_hdr i JOIN cust_rep_xref x ON x.cust_id = i.cust_id JOIN sls_rep s ON s.rep_id = x.rep_id "
        "WHERE i.inv_dt BETWEEN '2025-07-01' AND '2026-06-30' AND i.stat_cd <> 'V' GROUP BY s.rep_id, s.quota_amt",
        ["quota_attainment#definition", "fiscal_calendar#fiscal-year", "void_invoices#exclusion"],
        True,
    ),
    (
        "erp-055",
        "What is the gross margin by product group description for orders placed in 2026?",
        "SELECT g.grp_desc, SUM((l.unit_prc - m.std_cost) * l.qty_shp) FROM so_line l JOIN so_hdr o ON o.so_id = l.so_id JOIN inv_mst m ON m.item_id = l.item_id JOIN prod_grp g ON g.prod_grp_cd = m.prod_grp_cd "
        "WHERE o.ord_dt >= '2026-01-01' AND o.stat_cd <> 'X' GROUP BY g.grp_desc",
        ["gross_margin#line-margin", "order_status_rules#revenue-reporting"],
        False,
    ),
    (
        "erp-056",
        "What were total invoiced sales in 2025 for each buying group? Show group descriptions.",
        "SELECT g.grp_desc, SUM(i.inv_amt) FROM cust_grp g JOIN cust_grp_xref x ON x.grp_cd = g.grp_cd JOIN ar_inv_hdr i ON i.cust_id = x.cust_id "
        "WHERE i.inv_dt BETWEEN '2025-01-01' AND '2025-12-31' AND i.stat_cd <> 'V' GROUP BY g.grp_desc",
        ["buying_groups#membership", "void_invoices#exclusion"],
        True,
    ),
    (
        "erp-057",
        "How many technician labor hours were spent on service orders covered by a premium contract?",
        "SELECT SUM(l.hrs) FROM svc_labor l JOIN svc_ord o ON o.svc_id = l.svc_id WHERE EXISTS (SELECT 1 FROM svc_contract c WHERE c.cust_id = o.cust_id AND o.open_dt BETWEEN c.start_dt AND c.end_dt AND c.lvl_cd = 'PRM')",
        ["service_contract_coverage#covered-service", "technician_utilization#labor-hours"],
        False,
    ),
    (
        "erp-058",
        "Which sales rep ids cover territories in the West region?",
        "SELECT DISTINCT x.rep_id FROM rep_terr_xref x JOIN terr_mst t ON t.terr_cd = x.terr_cd JOIN region_mst r ON r.region_cd = t.region_cd WHERE r.region_nm = 'West'",
        ["territory_reporting#territory-coverage"],
        True,
    ),
    (
        "erp-059",
        "List late purchase order lines with the vendor name, item number and quantity still to receive.",
        f"SELECT v.vend_nm, m.item_cd, l.qty_ord - l.qty_rcv FROM po_hdr h JOIN po_line l ON l.po_id = h.po_id JOIN vend_mst v ON v.vend_id = h.vend_id JOIN inv_mst m ON m.item_id = l.item_id "
        f"WHERE h.stat_cd = 'O' AND h.exp_dt < {RD} AND l.qty_rcv < l.qty_ord",
        ["late_purchase_orders#definition", REP],
        False,
    ),
    (
        "erp-060",
        "Which customers currently on credit hold have placed high-value orders? Give customer names and order ids.",
        "SELECT DISTINCT c.cust_nm, o.so_id FROM cust_hold h JOIN cust_mst c ON c.cust_id = h.cust_id JOIN so_hdr o ON o.cust_id = c.cust_id "
        "WHERE h.hold_typ = 'CR' AND h.rel_dt IS NULL AND o.stat_cd <> 'X' AND o.tot_amt > 10000",
        [
            "credit_policy#credit-hold",
            "high_value_orders#definition",
            "order_status_rules#revenue-reporting",
        ],
        False,
    ),
]

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "eval" / "erp_questions.jsonl"
    with out.open("w") as fh:
        for qid, q, sql, rules, join in Q:
            fh.write(
                json.dumps(
                    {
                        "qid": qid,
                        "question": q,
                        "gold_sql": sql,
                        "gold_rule_ids": rules,
                        "has_join_table": join,
                        "notes": "",
                    }
                )
                + "\n"
            )
    print(f"wrote {len(Q)} questions to {out}")
