# Late purchase orders
## Definition
A purchase order line is late when its PO is still open (`po_hdr.stat_cd` = 'O'), the expected receipt date `exp_dt` is before the reporting date, and the quantity received is below the quantity ordered (`po_line.qty_rcv` < `qty_ord`).
