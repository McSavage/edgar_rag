# What the AI build-out looks like in SEC filings

I started this project to work out a number: the levelised cost of compute, in dollars per petaFLOP-hour, for a data center. I did not expect SEC filings to help much. Companies report capital expenditure as one line, and that line says nothing about megawatts, servers or what is still under construction.

I was half right. The headline numbers are thin. But the notes to the financial statements hold more than I expected, and nobody reads them side by side. So I built a pipeline that pulls every 10-K and 10-Q since 2020 for Amazon, Alphabet, Meta, Microsoft, Oracle, CoreWeave, Dominion Energy and SpaceX into a database: about 52,000 reported figures and 50,000 passages of text from 177 filings, through Q3 2026.

Here is what it shows. All figures are from the filings themselves, as of 13 December 2026. The database is updated as new filings arrive.

## 1. Capex has grown almost twelvefold in six years

Quarterly capital spending by the five hyperscalers and CoreWeave went from $21B in the first quarter of 2020 to $240B in the third quarter of 2026.

![Quarterly cash capex, five hyperscalers plus CoreWeave](figures/01_quarterly_capex.png)

For the five hyperscalers, by calendar year:

| | 2020 | 2022 | 2024 | 2025 | Latest four quarters |
|---|---|---|---|---|---|
| Capex, $B | 97 | 158 | 239 | 412 | 691 |

One detail matters here. Companies only report cash flows year-to-date, and there is no quarterly filing for the fourth quarter. Three of every four points on this chart had to be derived by subtraction.

## 2. Two of the five now spend more than they earn in cash

Capex as a share of revenue has more than doubled at every company since 2021. The sharper test is capex against operating cash flow. Above 100%, the build-out is funded by debt, leases or equity, not by the business.

![Capex as a share of revenue and of operating cash flow](figures/02_capex_intensity.png)

| | Capex / revenue | Capex / operating cash flow |
|---|---|---|
| Microsoft | 39% | 69% |
| Meta | 43% | 78% |
| Alphabet | 34% | 89% |
| Amazon | 27% | 128% |
| Oracle | 105% | 161% |
| CoreWeave | 279% | 384% |

Oracle's capex over the last four quarters was larger than its revenue.

## 3. The shadow pipeline: $1.35 trillion of leases that have not started

This is the number I did not know existed. Each company discloses, in one sentence of its lease note, the future payments on leases it has signed but that have not yet begun. These are mostly data centers someone else is building. They are not on the balance sheet and not in capex.

![Leases signed but not yet commenced](figures/03_leases_not_commenced.png)

| | Latest, $B | Two years earlier, $B |
|---|---|---|
| Microsoft | 365 | 116 |
| Meta | 356 | 18 |
| Oracle | 288 | 23 |
| Amazon | 165 | 50 |
| Alphabet | 131 | 4 |
| CoreWeave | 47 | n/a |

Across the six that is $1,351B. These are undiscounted totals over lease terms of up to about 20 years, so they are a measure of committed capacity, not of one year's spending.

## 4. Demand on paper, and capacity not yet switched on

Two more figures from the notes. Remaining performance obligations are signed customer contracts not yet recognised as revenue. Construction in progress is money already spent on capacity that is not yet operating.

![Contracted revenue backlog and construction in progress](figures/04_backlog_and_construction.png)

Microsoft, Oracle, Amazon and Alphabet each report a backlog between $568B and $683B. For Oracle that is 9 times its annual revenue; for CoreWeave, 13 times. Alphabet has $145B of assets not yet in service, close to a full year of its capex.

## 5. Cash capex understates the build-out

Capacity that arrives under a lease never passes through the capex line. Adding the leased assets each company took on changes the picture for some more than others.

![Capacity added per fiscal year: purchased and leased](figures/05_bought_vs_leased.png)

In the latest fiscal year, leases were about 29% of capacity additions at Oracle and 20% at Microsoft (31% the year before), against 6% at Alphabet and 10% at Meta.

## 6. The depreciation bill has barely started to arrive

Capex reaches the income statement later, as depreciation. Oracle is spending 8 times its current depreciation, Alphabet 5.7 times, Meta 4.2 times. Even if capex stopped growing today, depreciation would keep rising for years.

![Capex relative to depreciation, and depreciation as a share of revenue](figures/06_depreciation.png)

The other lever is how long a server is assumed to last, and that lives only in the text. Alphabet moved servers from three years to four in 2021, then to six in 2023, and said the second change would cut that year's depreciation by about $3.4B. Amazon moved servers from four years to five in 2022.

## 7. The cloud segments

AWS, Microsoft's Intelligent Cloud and Google Cloud now earn similar operating margins, between 36% and 41%. Google Cloud was losing money until 2023.

![Cloud segment revenue, margin, and AWS capex intensity](figures/07_cloud_segments.png)

Amazon is the only one of the three that discloses capex by segment. AWS capex was 124% of AWS revenue in the latest quarter: $57B of spending against $46B of sales.

## 8. The grid side

Dominion Energy's Virginia utility serves Northern Virginia's "Data Center Alley". Its segment capex went from $2.6B in 2018 to $10.5B in 2025. In its own words, data centers were about 20% of Virginia Power's electricity sales in the report filed in 2023, and 28% for 2025.

![Capex growth: hyperscalers against Dominion Energy](figures/08_dominion_vs_hyperscalers.png)

Indexed to 2020, hyperscaler capex is up sevenfold and Dominion's has doubled. A regulated utility cannot build at the speed of its customers.

## 9. CoreWeave, the pure play

CoreWeave's filings carry the one physical quantity among the figures I extracted: megawatts of contracted power not yet delivered, 807 MW at the end of September 2026.

![CoreWeave: revenue, capex, debt, leases and contracted power](figures/09_coreweave.png)

Quarterly revenue reached $3.7B in the third quarter of 2026, against $9.4B of capex in the same quarter and $47B of debt at the end of it.

## 10. Power is now a risk factor

The share of each annual report that mentions data centers together with power or energy stayed low through the reports filed in 2025, then jumped in those filed in 2026 at Microsoft, Alphabet and Oracle.

![Share of each 10-K mentioning data centers with power or energy](figures/10_power_language.png)

## What I take from it

Filings will not give me a cost per petaFLOP-hour. They do not disclose megawatts, chip counts or utilisation, with CoreWeave the partial exception.

They do give the financial outline of the build-out, and three things in it surprised me: the size of the lease pipeline sitting off the balance sheet, how far depreciation still has to rise, and how much capacity has been paid for but is not yet running.

Some cautions. Companies define these items differently, so compare each one with its own history before comparing across companies. Microsoft and Oracle have fiscal years that do not end in December; I placed each quarter in the calendar quarter it ends in. And companies restate prior years: Microsoft's depreciation for fiscal 2025 was first reported as $34.2B and a year later as $29.4B.

The pipeline, the database schema and the notebook behind every chart are on GitHub: https://github.com/McSavage/edgar_rag
