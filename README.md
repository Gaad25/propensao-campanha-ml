# Who should the bank call?

A propensity model judged by campaign **profit**, using the UCI Bank Marketing data (41,188 clients, 2008–2010).

**Question:** which clients should the bank call to maximise profit, and how much more does that earn than calling everyone?

**Answer:** under the base assumptions, call everyone. The model earned **R$ 9,740 less** than that simple rule in the test period.

> The cost per call (R$ 10) and margin per subscription (R$ 100) are **hypothetical**. They do not come from the bank or the dataset. Change them in `config.yaml` or in the app.

## Three findings

1. **The model lost to "call everyone".** It earned R$ 155,910 against R$ 165,650 (95% CI of the difference: −R$ 12,960 to −R$ 6,659). A call pays off above 10% conversion, and the test period converted at 25.4%, so skipping clients cost more than it saved.
2. **The model aged.** Conversion was 4.8% in the training period and 25.4% in the test period. Within each test month, the model ranked clients barely better than chance (average ROC-AUC 0.51). Retraining every month raised that to 0.62, but still earned R$ 4,190 less than calling everyone.
3. **How calls are counted changes the answer.** Charging for every call attempt recorded, instead of one per client, the same model earned R$ 56,130 against R$ 45,510 for calling everyone (+R$ 10,620, 95% CI R$ 7,160 to R$ 14,151).

| Rule on the test period (10,755 clients) | Calls | Subscriptions | Profit |
|---|---:|---:|---:|
| Call nobody | 0 | 0 | R$ 0 |
| **Call everyone** | 10,755 | 2,732 | **R$ 165,650** |
| Model, cutoff chosen on validation (0.134) | 8,799 | 2,439 | R$ 155,910 |
| Random clients, same number of calls (expected) | 8,799 | 2,235 | R$ 135,523 |
| Model, theoretical cutoff (0.10) | 9,806 | 2,617 | R$ 163,640 |
| Model, default cutoff (0.50) | 1,123 | 464 | R$ 35,170 |
| Perfect foresight (upper bound) | 2,732 | 2,732 | R$ 245,880 |

The model does beat random selection at the same number of calls, but mostly by recognising better months, not better clients within a month.

![Profit curve on the test period](reports/figures/lucro_teste.png)

![Monthly conversion](reports/figures/conversao_mensal.png)

Chart labels, code comments and the app are in Portuguese.

## When would the model pay off?

Each cell picks the cutoff on validation and measures the gain over the best simple rule (call everyone or nobody) on test. Gains appear in 5 of 20 cells, all with a break-even rate (cost ÷ margin) between 20% and 40%, close to or above the average conversion.

![Sensitivity to cost and margin](reports/figures/sensibilidade.png)

## How to run

Windows, Python 3.12. One command installs everything, downloads the data, trains, evaluates and tests:

```
rodar_tudo.bat
```

Then open `abrir_app.bat` (Streamlit) or `abrir_mlflow.bat` (experiments). To score new clients:

```
set PYTHONPATH=src
.venv\Scripts\python -m propensao.predicao exemplos\clientes_novos.csv output.csv
```

The output adds `probabilidade` and `decisao` (`ligar` / `não ligar`, meaning call / do not call).

![App](docs/img/app.png)

## Methodology

- **Time split, never random.** Train May–Dec 2008 (27,682), validation Mar–Apr 2009 (2,739), test May 2009–Nov 2010 (10,755). The file has no year, so it is rebuilt from the row order. The boundary was set after looking at monthly counts and conversion rates, before any model was trained.
- **No leakage.** `duration` is only known after the call. `campaign` holds the final number of attempts. Both are excluded. Adding `duration` back lifts validation PR-AUC from 0.31 to 0.40.
- **Explicit cleaning.** `pdays = 999` becomes missing plus an indicator, `unknown` stays as a category, and 12 exact duplicates are removed.
- **Candidates.** Logistic regression, Random Forest and HistGradientBoosting: 33 combinations, all preprocessing inside a scikit-learn `Pipeline` fitted on train only.
- **Selection by validation profit.** Winner: Random Forest. Its validation gain over calling everyone was only R$ 1,210, and the 95% CI (−R$ 110 to R$ 2,600) already included zero.
- **Calibration.** Before calibration the model predicted 5% on average where 21% subscribed, so the theoretical 10% cutoff would have called nobody. A sigmoid fitted on validation fixed the scale.
- **Test used once.** The protocol was written in [`docs/decisoes.md`](docs/decisoes.md) before any model was scored on the test period. Nothing was tuned afterwards. Later reruns only checked reproducibility and added descriptive breakdowns.

| | PR-AUC | ROC-AUC | Brier | Lift top 10% | Lift top 20% |
|---|---:|---:|---:|---:|---:|
| Validation (calibrated) | 0.315 | 0.657 | 0.156 | 1.64 | 1.67 |
| Test | 0.350 | 0.621 | 0.189 | 1.64 | 1.54 |

PR-AUC depends on the conversion rate, so it is not comparable across the two rows.

## MLflow

Every run logs parameters, metrics, data hash and cost assumptions. Trained models also log charts and the model itself. The final one is registered with the alias `champion` and carries its cutoff as a tag.

![MLflow runs](docs/img/mlflow_runs.png)
![Registered model](docs/img/mlflow_model.png)

## Limitations

- Costs and margins are hypothetical, and the data is from Portugal, 2008–2010.
- The economy and the mix of clients changed together, so the rise in conversion cannot be attributed to either one.
- The data only covers clients the bank chose to call. Nothing is known about the others.
- The bootstrap resamples clients as if they were independent. Clients in the same month are not, so the true uncertainty is wider.
- Probabilities and cutoff were both fitted on a two-month validation period.
- The model uses age, marital status and occupation. See the [model card](MODEL_CARD.md).

## Data and credits

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Paper: Moro, S., Cortez, P., & Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. *Decision Support Systems*. https://doi.org/10.1016/j.dss.2014.03.001

The raw file is not stored here. `exemplos/` and `reports/` contain data derived from it. Code under the MIT License.
