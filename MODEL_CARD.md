# Model card: propensao-campanha

**Model:** Random Forest (300 trees, depth 6) with sigmoid calibration. Returns the probability that a client subscribes to a term deposit and a call / do not call decision at a 0.134 cutoff.

**Intended use:** portfolio and teaching. It shows how to turn probabilities into a cost-based decision.

**Not for:** real campaigns, credit decisions, pricing, or any decision about real people.

**Data:** Bank Marketing (UCI), a Portuguese bank, May 2008 to November 2010. The data is more than 15 years old and covers the financial crisis. It only includes clients the bank chose to call.

**Performance (test, May 2009 to Nov 2010):** PR-AUC 0.350 (base rate 0.254), ROC-AUC 0.621, Brier 0.189. Profit R$ 155,910, which is **below** calling everyone (R$ 165,650). The `champion` alias marks the best candidate on validation, not a recommendation to deploy.

## Age, marital status and occupation

The model uses all three. The rule set before the ablation was to drop them if that cost up to 2% of validation profit. It cost 3.8% (R$ 1,170), which is almost all of the model's validation gain (R$ 1,210). Age was the most important variable on validation.

The result is unequal treatment on the test period:

| Group | Share called | Actual conversion |
|---|---:|---:|
| Under 30 | 95% | 28% |
| 40 to 49 | 67% | 21% |
| 50 to 59 | 74% | 30% |
| Single | 93% | 26% |
| Married | 74% | 25% |
| Students | 100% (rounded) | 39% |
| Blue-collar | 67% | 13% |

Clients aged 50 to 59 converted **more** than those under 30 and were called **less**. Single and married clients converted at nearly the same rate but were called at very different rates.

Before any real use: legal review, a model without these variables, and monitoring of call rates by group. Other variables, such as education, can still act as proxies.

## Other limits

- Ranking within a month is close to chance (average ROC-AUC 0.51).
- On test, the highest scores are overconfident: the top tenth averages about 64% predicted and 42% actual.
- Permutation importance shows what the model uses, not what causes a subscription. Economic indicators score zero because, on validation, they barely vary and stay outside the training range.
