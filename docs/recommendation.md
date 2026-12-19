# Recommendation: who should get the women's merchandise email?

_For the marketing team. Generated from `results/` by `make report`._

## Decision

Send the women's email to **new customers (first purchase in the past 12 months)**. That is 50% of the list.

The customer-scoring model did not reliably beat this simple rule: on held-out customers the difference was -$29 per 10,000 customers, anywhere from -$786 to $734. When a complex tool cannot show a clear gain, the simple rule is cheaper to run and easier to explain.

## Expected gain

Assuming $0.10 per email and a 30% margin on each order (average order $115), per 10,000 customers:

- **Recommended:** about 25 extra orders and $375 extra profit (plausible range -$315 to $1,100).
- **Emailing everyone:** about 31 extra orders and $70 (range -$1,091 to $1,177).
- **Gain over emailing everyone:** $305 per 10,000 customers (range -$463 to $1,154), while sending 50% fewer emails. The gain over emailing everyone is not certain: the range includes zero.

The ranges are wide because few people buy in any two-week window (0.58% without the email), so a small number of orders decide everything. Plan on the middle estimate but expect real results to vary.

## Who responds

The customers the email moves most are: spent up to $46 last year, last purchase within 4 months (about 6% of customers). In held-out data their purchase rate rose by 0.55 percentage points with the email (range -0.98 to 2.07), so this profile is a lead to test, not a proven fact.

## What to test next

1. **Confirm it live:** send the next campaign by this rule to half the list and to everyone in the other half, and compare profit.
2. **Try the men's email:** it raised purchases more (+0.68 pp vs. +0.31 pp for the women's email). Test the two head to head. In this data, sending the men's email to everyone earned about $1,355 per 10,000 customers (range $231 to $2,560), and letting a model pick the email per customer did not clearly do better (-$334, range -$1,111 to $463).
3. **Measure longer:** track orders, unsubscribes and repeat buying beyond two weeks.
