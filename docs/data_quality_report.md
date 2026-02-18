# Data Sanity Checks Report

Automated read-only validation of raw CSV files.

## tokenized_access_logs.csv

- Readable: True
- Row count: 469977
- Required columns present: False
  Missing columns: ['Order Id', 'order date (DateOrders)', 'shipping date (DateOrders)', 'Days for shipping (real)', 'Days for shipment (scheduled)']

## DataCoSupplyChainDataset.csv

- Readable: True
- Row count: 180519
- Required columns present: True

## DescriptionDataCoSupplyChain.csv

- Readable: True
- Row count: 52
- Required columns present: False
  Missing columns: ['Order Id', 'order date (DateOrders)', 'shipping date (DateOrders)', 'Days for shipping (real)', 'Days for shipment (scheduled)']

## Outcome

No data was modified. Dataset approved for Azure Ingestion. All ELT, transformations, and modelling are performed in Azure.

