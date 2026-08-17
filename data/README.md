# Data access and placement

## Source

The empirical analysis uses Dunnhumby's **Let's Get Sort-of-Real** full dataset,
available from https://www.dunnhumby.com/source-files/. The provider distributes the
full dataset as nine compressed parts. Users must obtain the data directly from the
provider and comply with the provider's terms.

No raw transaction file, customer-level file, basket-level file, weekly edge list, or
other restricted derivative is included in this repository.

## Audited analysis population

- 307,532,073 transaction rows before the stated exclusions.
- 47,098,503 baskets, identified by `BASKET_ID`.
- 117 fiscal weeks, from 10 April 2006 to 6 July 2008, using `SHOP_WEEK`.
- 250 `PROD_CODE_10` categories in a fixed node universe.
- 1,045 zero-spend rows removed before graph construction.
- No negative-spend rows.
- 59,534,209 rows (19.3587%) have missing `CUST_CODE`; these rows are retained because customer identity is not used in the edge formula.
- No edge threshold is applied.

## Required fields

The graph-building route requires, at minimum, `SHOP_WEEK`, `BASKET_ID`,
`PROD_CODE_10`, and the transaction-spend field used by the preflight exclusion.
`CUST_CODE` is audited but is not used to define category co-purchase edges.

## Expected layout

Place the provider's nine raw archives in a directory outside this repository and set
`DUNNHUMBY_RAW_DIR` to that directory. Do not copy the archives into `data/`.

Run:

```text
python 01_data_preparation/dunnhumby_real_zip_preflight.py --help
python 01_data_preparation/build_real_weekly_copurchase_graphs.py --help
```

The preflight must confirm nine input parts, 117 fiscal weeks, and the required column
set before graph construction. The graph builder must then reproduce the fixed
250-category node universe and the audit totals above. Local absolute paths appearing
in historical scheduler wrappers are not release interfaces; use command-line
arguments or environment variables.

