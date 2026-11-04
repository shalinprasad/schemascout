# Territory and region reporting
## Rollup
Customers belong to a sales territory (`cust_mst.terr_cd`); each territory rolls up to a region (`terr_mst.region_cd`, names in `region_mst`). Regional sales reports group invoiced sales this way.
## Territory coverage
Which reps cover which territory is stored in `rep_terr_xref`.
