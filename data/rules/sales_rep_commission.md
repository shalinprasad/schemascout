# Sales rep commission
## Commission base
Reps earn commission on invoiced sales (not orders) of the customers assigned to them. Assignments and the commission split live in the customer-rep cross reference `cust_rep_xref`; `pct_split` is the rep's share of each customer's sales (two reps can split 50/50).
## Rates
The rate is the rep's commission plan base percent (`comm_plan.base_pct`, plan assigned in `sls_rep.comm_plan_cd`). Above the quota threshold the accelerator percent applies.
## Rep on the order
The rep stamped on a sales order (`so_hdr.rep_id`) is informational only and is not used for commission.
