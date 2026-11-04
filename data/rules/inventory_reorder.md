# Inventory reorder rules
## Reorder trigger
An item needs reordering at a warehouse when available stock (on hand minus allocated, `inv_loc.qty_oh - qty_alloc`) is at or below the reorder point (`inv_loc.reorder_pt`).
## Order from the primary vendor
Replenishment purchase orders go to the item's primary vendor: the row in the item-vendor cross reference `item_vend_xref` with pri_flg = 'Y'.
## Discontinued items
Discontinued items (`inv_mst.stat_cd` = 'D') are never reordered.
