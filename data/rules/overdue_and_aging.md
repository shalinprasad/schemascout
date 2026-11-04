# Overdue invoices and aging
## Overdue definition
An invoice is overdue when it still has an open balance (`ar_inv_hdr.bal_amt` > 0) and its due date (`due_dt`) is before the reporting date. Void invoices (stat_cd = 'V') are never overdue.
## Aging buckets
Days past due = reporting date minus due date. Buckets: current (not yet due), 1-30, 31-60, 61-90 and over 90 days.
