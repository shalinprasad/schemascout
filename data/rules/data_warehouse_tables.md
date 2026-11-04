# Which tables to use
## Production tables only
Reports must use production tables. Tables prefixed stg_ (staging) or tmp_ (temporary), tables suffixed _bak (backups) or a year such as _2021 (archives), and aud_ audit tables are not authoritative and must not be used for reporting.
