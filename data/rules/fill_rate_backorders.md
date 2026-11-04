# Fill rate and backorders
## Fill rate
Line fill rate is quantity shipped divided by quantity ordered on sales order lines (`so_line.qty_shp` / `qty_ord`).
## Backorder
A line is backordered when its order is closed (stat_cd 'C') but less was shipped than ordered.
