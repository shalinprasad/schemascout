# Credit policy
## Credit limit
Each customer has a credit limit (`cust_mst.credit_lmt`). A customer is over limit when the total open AR balance across all their open invoices exceeds the credit limit.
## Credit hold
Accounts over limit are placed on credit hold (hold_typ 'CR' in `cust_hold`). A hold is active while its release date `rel_dt` is NULL. Customers on active hold also show stat_cd = 'H' in the customer master.
## Credit limit reviews
Changes to credit limits are logged in `cust_crdt_hist` with the effective date and the user who made the change.
