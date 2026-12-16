"""Explicit bindings between public local tool contracts and their dispatchers."""

from integrations.oel_mcp import (
    access_chain_tools,
    campaign_tools,
    checkpoint_tools,
    covariance_tools,
    imaging_tools,
    interchange_tools,
    lifecycle_tools,
    planetary_tools,
    rf_tools,
    scale_catalog_tools,
    science_tools,
    standalone_tools,
    study_product_tools,
    tracking_tools,
    trajectory_design_tools,
)

FAMILIES = (
    trajectory_design_tools,
    science_tools,
    access_chain_tools,
    checkpoint_tools,
    imaging_tools,
    lifecycle_tools,
    campaign_tools,
    interchange_tools,
    tracking_tools,
    standalone_tools,
    planetary_tools,
    study_product_tools,
    rf_tools,
    scale_catalog_tools,
    covariance_tools,
)
CONTRACTS = tuple(contract for family in FAMILIES for contract in family.CONTRACTS)
DISPATCH = {contract.tool_id: family.dispatch for family in FAMILIES for contract in family.CONTRACTS}
