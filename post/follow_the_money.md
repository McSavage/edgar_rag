# Who gets paid for the AI build-out

[My last post](ai_buildout_in_the_filings.md) followed the spenders. Five hyperscalers and CoreWeave now spend about $240B a quarter on capex. On top of that they hold $1.35 trillion of signed data-center leases that have not yet started. That post answered the question of who is buying. This one asks who is selling.

So I added seven companies to the database, chosen because each sits on the other side of those contracts. NVIDIA sells the chips. Anthropic, which listed on Nasdaq in November, is a lab buying compute. Constellation, Vistra and Talen are power producers selling electricity to data centers under 20-year contracts. AEP and Exelon join Dominion as regulated utilities; between them they own the wires in four PJM zones (Dominion's DOM, AEP's own zone, and Exelon's ComEd and PECO). The database now holds 320 filings, about 102,000 reported figures, 107,000 passages of text and 36,000 tables from 15 companies, through the filings of early December 2026.

All figures are from the filings themselves, as of 13 December 2026. The database is updated as new filings arrive. Where a figure appears only in the text of a filing and not in its tagged financial data, I say so.

## 1. NVIDIA's hyperscale sales equal about a quarter of the buyers' capex

In the quarter to October 2026, NVIDIA sold $60.1B to what it calls hyperscale customers: the public clouds and the largest consumer internet companies. That equals 25% of the $240B that the five hyperscalers and CoreWeave spent on capex in the same quarter. Since the start of 2025 the share has been between 24% and 32%.

![Hyperscaler and CoreWeave capex against NVIDIA revenue](figures/fm01_nvidia_vs_capex.png)

Measured by NVIDIA's total revenue, the ratio is about twice as high. It has been around half since mid-2023; in 2020 and 2022 it was about a sixth.

| | 2020 | 2022 | 2023 | 2024 | 2025 | Latest four quarters |
|---|---|---|---|---|---|---|
| Capex, five hyperscalers + CoreWeave, $B | 97 | 158 | 154 | 248 | 422 | 719 |
| NVIDIA total revenue, $B | 17 | 27 | 61 | 131 | 216 | 362 |
| Ratio | 17% | 17% | 40% | 53% | 51% | 50% |

This does not mean half of every capex dollar goes to NVIDIA. Capex also buys land, buildings, power equipment and other chips (Amazon's Trainium, Google's TPUs). And NVIDIA sells to many buyers besides these six: hyperscale customers were 56% of its data center revenue in the quarter to October 2026. What stands out is how steady the ratio has been for three years, while both sides grew about sixfold.

The hyperscale match is not exact either. NVIDIA does not name the companies in the group, and it counts AI clouds separately. In August 2026 it also moved one company into the group and restated earlier periods; I use the restated figures. The filings give no hyperscale figure for the quarter to January 2026, hence the gap in the line.

The customer list is short. In the quarter to October 2026, three direct customers accounted for 14%, 11% and 11% of NVIDIA's revenue. NVIDIA also notes that "one AI research and deployment company contributed a meaningful amount of our revenue by purchasing cloud services from our customers". In other words, a lab rents capacity from the clouds, and the clouds buy NVIDIA hardware to provide it.

NVIDIA's fiscal quarters end about four weeks after calendar quarters, so I placed each one in the calendar quarter it mostly covers. Its quarter to 25 October 2026 sits against the hyperscalers' July–September quarter.

## 2. The margin sits with the chips

NVIDIA's data center segment (Compute & Networking) now earns more operating profit than AWS, Microsoft's Intelligent Cloud and Google Cloud combined.

![Segment operating income and margin: NVIDIA against the three cloud segments](figures/fm02_margin_stack.png)

In the quarter to June 2026, the three cloud segments together earned $41.4B of operating income. NVIDIA's segment earned $62.7B. In early 2023 the clouds earned about seven times as much as NVIDIA's segment. NVIDIA first overtook them at the end of 2024 and has stayed ahead since the second quarter of 2025. The margins tell the same story: 71% at NVIDIA, against 36% to 41% at the three clouds. The chart stops at June 2026 because Microsoft re-drew its segments from the September quarter. In that quarter NVIDIA's segment earned $75.3B, against $28.9B for AWS and Google Cloud together.

For anyone working out the cost of compute, this may be the most useful number in the database. NVIDIA's gross margin is 75%, so it sells its products for about four times what they cost to make. No other input to the cost of compute carries a margin that large.

## 3. NVIDIA now commits like a hyperscaler

NVIDIA is no longer only a seller. Its supply and capacity commitments to its own suppliers, mostly for memory and manufacturing capacity, rose from $31B at the start of 2025 to $390B at the end of October 2026. That is more than its revenue over the last four quarters ($362B).

![NVIDIA supply and capacity commitments](figures/fm03_nvidia_commitments.png)

These figures come from the text of the filings, not the tagged data. The figures cover supply and capacity only, with one exception. The July 2025 quarterly report gives a single total of $45.8B that also includes cloud-service, investment and other commitments, so the hollow bar for that quarter is an upper limit.

Three other commitments point the same way:

- **Equity stakes**: $114B of equity investments plus $20B committed, as of October 2026, in "frontier labs, infrastructure financiers, and other private companies".
- **Leases**: data-center leases signed but not yet started rose from $7.1B in July 2025 to $32.4B in April 2026. NVIDIA says they are for engineering and testing and "may" be assigned to third parties.
- **Buying back capacity**: under "neocloud cloud service agreements", neoclouds buy NVIDIA's systems and NVIDIA commits to rent capacity back. The commitments take effect only if the neocloud "secure[s] financing" and the capacity is "deployed, made operational, and accepted". In NVIDIA's words, "the substantial majority of these commitments have not yet taken effect."

The last item is where the chain loops back on itself: the seller helps fund its own customers' purchases and becomes a customer of the capacity it sold.

## 4. A buyer's view: Anthropic's prospectus

Anthropic has filed only its IPO prospectus so far, so it has no tagged financial data yet. The prospectus text is unusually specific.

![Anthropic revenue, and committed spend by when it falls due](figures/fm04_anthropic.png)

Revenue went from $41M in 2023 to $386M in 2024, $4.6B in 2025 and $33.2B in the first nine months of 2026. Against that, the company has "an aggregate committed spend of approximately $900.9 billion, substantially all of which is related to compute and infrastructure": $70.7B due in the twelve months after September 2026, $451.6B by the end of 2030, and the rest between 2031 and 2045. It held $146.6B of liquidity before the offering.

Three details from the prospectus explain how a buyer sees the build-out:

- **Lead time.** Most compute is "contracted under multi-year commitments that we typically procure 12 to 18 months in advance of availability". When demand runs ahead, short-term compute "currently costs significantly more". It bought $5.0B of short-term compute in the September quarter alone.
- **Efficiency.** Revenue grew 1,127% year on year in that quarter, while compute and infrastructure expenses grew 382%.
- **Unbundling.** Under "Anthropic Direct", the company leases chips directly and hosts them in dedicated facilities. This separates "commitments for data center capacity from our commitments for the compute infrastructure deployed inside them". Data centers take longer to build but are "a smaller fraction of total compute costs", so it books the buildings early and the chips late.

A caution before adding these numbers to the last post's. Some of Anthropic's $901B is the same money that appears in the clouds' backlogs, which were between $568B and $683B each. One company's commitment is another's contracted revenue, and NVIDIA's $390B sits one link further up the chain. The totals cannot be summed.

## 5. The power sellers: long contracts, existing plants

The three power producers' contracted backlog (revenue under signed contracts not yet recognized) rose from about $5B in mid-2025 to about $23.5B at the end of September 2026.

![Power producers' remaining performance obligations](figures/fm05_power_backlog.png)

The contracts behind it are named in the filings:

| Seller | Buyer | Plant | Terms in the filing |
|---|---|---|---|
| Constellation | Microsoft | Crane (Three Mile Island Unit 1), restart | 20-year PPA |
| Constellation | Meta | Clinton | 20 years from June 2027 |
| Constellation | CyrusOne | Freestone and Thad Hill, Texas | 380 MW plus a further 380 MW; 400 MW |
| Vistra | AWS | Comanche Peak | 1,200 MW, 20 years, deliveries from Q4 2027, full by 2032 |
| Talen | AWS | Susquehanna | up to 1,920 MW to 2042 |

Two cautions. Backlog leaves out contracts with variable volumes or prices and those accounted as derivatives. Constellation says so, and many power contracts fall into those groups. Talen's backlog, for one, is entirely PJM capacity payments: its contract with AWS does not appear in it. And none of these filings gives a price per megawatt-hour. Megawatts and terms are disclosed; the price is not.

These sellers are mostly not building. Their capex runs at 0.9 to 2.8 times depreciation, against 4 to 8 times at the hyperscalers that build most heavily, and about 29% of Constellation's planned capex is nuclear fuel. The power producers grew by buying plants instead. Constellation's gross property jumped from $41.5B to $60.3B in the quarter it closed its acquisition of Calpine, the same quarter its backlog went from $1.0B to $12.0B. Talen's rose from $3.7B to $12.9B in a year through the Freedom, Guernsey and Cornerstone acquisitions. Constellation expects to spend $5.7B in 2026 and less, $4.7B, in 2027.

![Capex as a multiple of depreciation](figures/fm06_who_builds.png)

Over the last four quarters, the three power producers spent $8B on capex, against $719B by the hyperscalers and CoreWeave: about $1 for every $90.

## 6. The wires: the utilities borrow to keep up

The regulated utilities are building, at their own pace. Dominion's capex doubled from $6.0B in 2020 to $12.6B in 2025. AEP's rose from $6.3B to $8.5B, and Exelon's four utilities from $6.2B to $8.5B. Together the three spent $33B over the last four quarters, about $1 for every $22 the hyperscalers spent.

![Utility capex and long-term debt](figures/fm07_utilities.png)

Utilities have always borrowed to build: all three have spent more on capex than they generated in operating cash flow in every year since 2020. What has changed is the pace. Their combined long-term debt rose from $104B at the end of 2022 to $150B in September 2026 (+44%), and their annual interest expense from $3.8B to $6.2B between 2022 and 2025.

Their filings show the demand coming:

- AEP Texas has signed "Letters of Agreement for approximately 49 gigawatts of incremental load by 2031", and in July 2026 received about $2B of financial security (cash collateral, guarantees and letters of credit) under the related interconnection process.
- AEP's Ohio transmission company agreed in August 2026 to build three 765 kV lines for "a proposed 10.4 GW data center campus in Piketon, Ohio", targeted for the end of 2028, 2029 and 2030. The first 800 MW can be served on existing lines.
- In January 2026 the White House and all thirteen PJM governors issued a Statement of Principles. Its aim is that the cost of new capacity for large loads is "paid for by the large load customers".

The language shifted too, though less than you might expect. In Dominion's 10-K, the share of passages that mention data centers rose from 0.2% in 2020 to 3.5% in 2026. Exelon's 10-K barely mentions them (0.4%).

## 7. The clocks do not match

Putting every date the filings give on one chart shows the mismatch.

![Dates the filings put on the build-out](figures/fm08_timeline.png)

Chips are bought 12 to 18 months ahead. The power contracts start in 2027 and run to the 2040s. The transmission lines for the largest campus arrive between 2028 and 2030, and some grid upgrades for the Crane restart could take until December 2030. A 20-year power contract signed today will outlast three or four generations of the chips it feeds, at the five- to six-year server lives the hyperscalers now assume.

## What I take from it

Following the money one link further changes the picture from the first post in three ways.

**The profit and the risk sit in different places.** The chip maker earns a 71% margin, the clouds about 40%, and the power producers sell long contracts on plants they already own. The utilities, which take the longest-lived risk, are financing it with debt they recover through regulated rates.

**The commitments form a chain.** A lab commits to the clouds, the clouds lease data centers and buy chips, and the chip maker commits $390B to its own suppliers and rents capacity back from its customers. Each company's backlog is the next one's commitment. Several of the links are conditional, on financing at NVIDIA's neoclouds and on construction timetables for the leases.

**For the cost of compute, two inputs became visible and one stayed hidden.** The price of FLOPs carries a large margin, and that margin is now measurable quarter by quarter. Delivery dates are measurable too, and they are long. The price of firm power is not: the filings give megawatts and terms, never dollars per megawatt-hour.

Some cautions, in addition to those in the first post. NVIDIA's quarters are aligned to calendar quarters as described above. Anthropic's figures and NVIDIA's supply commitments are taken from filing text, not tagged data. Exelon's capex is the sum of its four utilities, because its consolidated figure included the generation business (now Constellation) until 2022.

The pipeline, and the script that draws every chart in this post (`post/follow_the_money_figures.py`), are on GitHub: https://github.com/McSavage/edgar_rag
