# Credit Default Prediction — Freddie Mac 2007 Vintage

Predicting the mortgage's default in the following 36 months, based on the data that is available at origination. Logistic regression, test AUC 0.816.

## Data

Dataset from 50,000 real mortgages from the 2007 vintage, Freddie Mac Single-Family Loan-Level Dataset. Two files: one file containing origination data (one record per mortgage), and another containing monthly performance data (3M rows and 320MB). Raw data not included in the repo — licensing and size. Free registration required at Clarity Data Intelligence.

## The problem

There is no default label. No default indicator in the dataset means that the target must be constructed using the monthly performance records. This is the most important part of the task.
The files contain sentinel values instead of nulls for missing values — 9999 for FICO, 999 for DTI and LTV. They look like numbers, so pandas sees no missing values there. The VantageScore field looked like it had full data, but turned out to be sentinel (100% sentinel) and, therefore, was completely empty. All fields were read as strings and then cast accordingly.

Building the label

Tested three definitions on 50,000 loans:

Definition	                                   Defaults	              Rate
Ever 180+ days delinquent	                     6,553	                13.1%
Ended in zero balance code 02/03/09	           4,261	                8.5%
Union of both	                                 6,870	                13.7%


The union only adds 317 loans on top of the delinquency definition alone — 93% of the credit events had already been at 180 days first, and this is logical since foreclosure follows the delinquency. Used the union anyway: it costs nothing and comes down to just one sentence.

One loan justified the use of the comparison. Loan F07Q10000581 exits with exit code 01 (voluntary payoff, looks healthy) but got to 17 months delinquent before getting modified. The outcome-based definition sees it as a good loan, while the delinquency-based one properly sees it as a default.

## The 36-month window

Loans have highly varied durations of observation — median 46 months, range from 0 to 230 months. A loan that was refinanced after month 14 cannot be considered a non-default; it exits before the test has run its full course. It is right-censoring, and it is not random: refinancing needs good credit, and early exits are thus skewed towards better-quality borrowers.
Window	    Dropped to censoring	Kept	    Defaults	    Rate
24 months	  11,321	              38,679	  2,015	        5.2%
36 months	  18,170	              31,830	  3,616	        11.4%

Selected 36 months. More expensive to get more loans, but it discovers 80% more defaulters – the 2007 vintage peaked somewhere between month 20 and 45, and a 24-month period wouldn't have covered the crisis.

Left 714 loans out due to missing debt-to-income ratio: 31,116 loans, 11.4% default probability.

Still underestimates. The lifetime default is 13.7%.

## Results

83 features (10 numerical and 73 one-hot). Stratified sample, 24,892 for training and 6,224 for testing. Standardization using the scaler trained on training data only. Class balance weights.

Model	                    Test AUC
Logistic regression	      0.816
XGBoost	                  0.813


They are equal. XGBoost did not find anything that the linear model had missed, meaning that there are nearly linear relationships without interactions in the data. Logistic regression kept because they are similar in their performance and have interpretable coefficients, as banks should provide explanation for taking adverse action notices.

Coefficients

Standardized.

Feature	                  Coef	
CLASSIC FICO	            −0.73	  Better credit, lower risk
CLTV	                    +0.65	  Less equity, less cushion when prices fall
Number of borrowers	      −0.40	  Two incomes means redundancy
Original interest rate	  +0.38  	Not causal — the lender priced risk in at origination
Original UPB	            +0.36	  Larger loans default more
Florida	                  +0.28	  Bubble epicenter
Texas                    	−0.23	  No speculative bubble

FICO and CLTV are almost identical in value. The credit score draws all the attention, but the relative equity stake was just as important in this crisis.

## Threshold

The model gives probabilities; a lending decision requires a yes/no. Where you set the cutoff point is a business decision, not a modeling decision. The test set has 709 defaults:


Cutoff	Caught	Missed	Good borrowers rejected	Precision	Recall
0.50	  543	    166	    1,550	                   0.26    	0.77
0.70	  355	    354	    609	                     0.37	    0.50

kept 0.50 — a foreclosure is much more expensive for a lender than a foregone loan. Changing the cost assumptions would invert the results, which is the idea.

Accuracy at 0.50 is 0.72, much worse than the 88.6% that one can achieve by predicting that no one will default. The most straightforward example of why accuracy is not the right metric in this case.

## Fairness

There are no race, gender, age, or income variables in the dataset because Freddie Mac does not collect protected attributes. Geographical variables were used as proxies since geographical areas tend to correlate with demographic attributes in the US.

False positive rate (misclassification of creditworthy applicants), states with 50+ non-defaulters:

Oklahoma 6.8% · Texas 8.5% · Virginia 11.3% — compared to — California 41% · Arizona 51% · Nevada 55% · Florida 57%

Eight times difference. False negatives rate (missed defaults) is equal: Florida 8%, Arizona 16%, California 18%, Texas 68%.

This model is tough on the “sand” states and relaxed on the others — two different harms on two different types of people. No race was observed, but the same geographical penalty leads to demographically different outcome. That's disparate impact.

This model does not mislead; the states did default at very high levels. Closing the gap comes at the cost of lowering prediction accuracy, which is a choice, not something to be fixed in the model.

AUC of 0.816 conceals all of the above. No single number will tell you if your model is ready for human consumption.

Disclaimer: Only 22 test set defaults in Texas makes 68% questionable. 110 defaults and 393 non-defaults in Florida is solid.
## Out-of-time validation

The model was trained entirely on 2007 loans, so the obvious question was whether it would still work on a different vintage. I ran the 2015 sample through the same pipeline with 50,000 loans, 3.47M performance records, the same label definition, and the same 36 month window. I then scored it using the model trained on 2007.

|                     | 2007 in-time | 2015 out-of-time |
| ------------------- | -----------: | ---------------: |
| AUC                 |        0.816 |            0.758 |
| Mean predicted risk |         ~11% |            10.2% |
| Actual default rate |        11.4% |        **0.61%** |

**Discrimination held. Calibration collapsed.**

The AUC only fell by 0.058, so the model still ranks 2015 borrowers reasonably well. That makes sense because low FICO and high CLTV are genuine risk factors across different markets, rather than something that only mattered during the 2007 crisis.

The much bigger problem is the predicted probabilities. The model predicts an average risk of 10.2% for the 2015 loans, while the actual default rate is only 0.61%. That means it is overstating the average risk by roughly 17 times.

Basically, the model learned 2007’s base rate and carried it into a completely different market. So the ranking still transfers, but the probabilities don’t. I would not use these probabilities for pricing without recalibration.

I also found an interesting issue with `CHANNEL_T`, which represents third party origination. It exists in the 2007 data but is completely absent from the 2015 data. I had to add the column as zeros and make sure the feature order matched the training data. Otherwise, the coefficients could end up being applied to the wrong columns without being immediately obvious.

That difference is also meaningful from a modeling perspective. Third party origination was a major source of bad loans in the 2007 data but was largely reduced afterward. The missing column in 2015 is another sign that the mortgage market had changed between the two vintages.

### Calibration

![Calibration curves](figures/calibration.png)

The 2015 calibration curve is almost flat. Loans predicted at around 20% risk actually defaulted at about 1%, while loans predicted at around 75% defaulted at about 9%. So the model is confidently overestimating risk across the range.

What surprised me more was that the 2007 model is also poorly calibrated on the same vintage it was trained on. Loans predicted at 90% defaulted at around 54%, while loans predicted at 55% defaulted at around 15%.

The reason is `class_weight="balanced"`. It helped the model pay more attention to the minority default class, but it also pushed the predicted probabilities upward. So the model became better at identifying defaults without those probabilities necessarily representing the actual likelihood of default.

This is an easy problem to miss if I only look at AUC. AUC tells me how well the model ranks borrowers, but it doesn’t tell me whether the probabilities themselves are accurate.

So the honest summary is that this is a good ranker but a poor probability estimator. It could be useful for triage, such as ranking the portfolio by risk and reviewing the highest risk loans, but the probabilities would need to be recalibrated before being used for pricing. Isotonic regression or Platt scaling on a held out dataset would be reasonable approaches.

One caveat is the 2015 calibration curve in the highest risk bin. There are only 268 defaults spread across 10 bins, so the extreme buckets are going to be noisy.


## Limitations
Single vintage. 2007 vintage loans are right in the thick of financial crisis. An AUC of 0.816 is higher than typical 0.65-0.75 for origination-only models since 11% default rate is easier to distinguish from normal vintage.
50 state dummies without regularization. Overfitting risk for low sample size states.
Geography cannot take place of fair lending analysis with protected attributes.

## Running it
notebooks/01_build_dataset.py — cleans origination data, handles sentinels, builds labels from performance records, applies the window, writes data/interim/model_df.parquet.

notebooks/02_model.py — reads the parquet, prepares features, splits, fits both models, evaluates, runs the fairness analysis.

Dependencies in requirements.txt. Raw files go in data/raw/sample_2007/, downloaded separately from Clarity. The header files from the dataset page are also required — the data files have no header row.
