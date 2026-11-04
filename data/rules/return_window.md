# Return window
## Standard window
Customers may return items within 30 days of the invoice date. Returns are recorded as RMAs in `rma_hdr`, linked to the original invoice (`rma_hdr.inv_id` -> `ar_inv_hdr.inv_dt`).
## Platinum window
Platinum customers have a 90-day return window.
## Late returns
An RMA dated after the customer's window closed is a late return and needs manager approval.
