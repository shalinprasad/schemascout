"""Schemas and tables: loaders, pooled catalog, gold tables, table documents."""

from schemascout.catalog.gold import GoldTableExtractor
from schemascout.catalog.loaders import BirdLoader, ErpLoader, SpiderLoader
from schemascout.catalog.schema_catalog import SchemaCatalog, connect_ro, table_id
from schemascout.catalog.table_doc import TableDocBuilder

__all__ = [
    "BirdLoader",
    "ErpLoader",
    "GoldTableExtractor",
    "SchemaCatalog",
    "SpiderLoader",
    "TableDocBuilder",
    "connect_ro",
    "table_id",
]
