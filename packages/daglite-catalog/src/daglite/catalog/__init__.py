"""Typed catalogs for lazy loading and explicit persistence."""

from __future__ import annotations

from daglite.catalog._base import Catalog
from daglite.catalog._base import CatalogSaveError
from daglite.catalog._validator import catalog_validator
from daglite.catalog.fields.core import catalog_field
from daglite.catalog.fields.core import subcatalog_field
from daglite.catalog.fields.fs import PartitionMap
from daglite.catalog.fields.fs import file_field
from daglite.catalog.fields.fs import folder_field
from daglite.catalog.fields.fs import merge_field
from daglite.catalog.fields.fs import partition_field
from daglite.catalog.fields.template import partition_template_field

__all__ = [
    "Catalog",
    "CatalogSaveError",
    "PartitionMap",
    "catalog_field",
    "catalog_validator",
    "file_field",
    "folder_field",
    "merge_field",
    "partition_field",
    "partition_template_field",
    "subcatalog_field",
]
