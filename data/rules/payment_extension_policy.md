# Payment extension policy
## Eligibility
A customer may be granted a payment extension on an overdue invoice only if the account has been open for at least 2 years as of the reporting date and the customer tier is Gold or Silver. Platinum accounts are handled by the key-account manager and Bronze accounts are not eligible.
Data: account open date is `cust_mst.open_dt`; tier is `cust_mst.cust_tier_cd` (GLD = Gold, SLV = Silver, see `cust_tier`).
## Limits
No customer may hold more than two approved extensions in any 12-month window. Extension requests and their approval flag are recorded in `ar_pmt_ext` (appr_flg Y = approved, N = denied, P = pending).
