## Jul 30 — origination file exploration
## Jul 30 — cleaned the origination file

Loaded 50,000 mortgage loans from 2007. The input data did not contain column names, hence, I had to generate them from another file – header.

Everything was read as text initially. If you leave pandas alone with guessing the data type of columns, then one of the missing values may be treated as a numeric code and therefore not recognized as missing.

There were three columns without any values:

* PRE HARP LOAN SEQUENCE NUMBER
* SPECIAL ELIGIBILITY PROGRAM
* VANTAGESCORE 4.0

The first two are HARP-related fields, but HARP started only in 2009, so their absence in 2007 data is understandable. VantageScore did not exist back then either. I dropped all three columns.

The tricky thing was VantageScore, which contained valid-looking data – `9999` in each row. However, `9999` is used to indicate an unknown value in the dataset, and thus the entire column was missing. There were zero missing values in this column in pandas' notation because there were no blank entries.

### Missing value codes I found

| column              | code | missing |     % |
| ------------------- | ---: | ------: | ----: |
| FICO                | 9999 |      38 | 0.08% |
| DTI                 |  999 |   1,124 |  2.2% |
| Number of borrowers |   99 |      23 | 0.05% |
| LTV                 |  999 |       1 |     — |
| CLTV                |  999 |       2 |     — |

DTI at 2.2% seemed to be the only one worthy of consideration. I toyed with the idea of adding the `DTI_was_missing` flag if the presence of no DTI is related to the default somehow, but decided to pass. At such a low percentage of missing values (2%), I do not see the added value from the increased complexity right now. Nonetheless, I will keep it in mind because it can become a valid question to ask.

MSA is missing in around 23% of loans. It does not mean that the data is bad because the non-metropolitan properties are not assigned an MSA. One of the things I would like to find out later is whether to drop the variable altogether or to treat the absence of MSA as a valid category (as there might be something to be gained from distinguishing between rural and metropolitan).

### Clean data description

* Average FICO Score: 725 (range: 300 – 844)
* Average interest rate: 6.37% (range: 4.25% – 9.00%)
* Median LTV: 77
* Around 75% of loans are the standard 30-year mortgages
* CLTV reaches 120 – in other words, the borrowers have already been over-leveraged on the date of the loan – which means that a second mortgage on top of the first one is involved.





### Aug 17 —  performance file
### Test case: loan F07Q10000581
Be fooled by this one. Its code at the end is 01, meaning "paid off voluntarily" -what a perfectly healthy loan!

But let me tell you that its past does not support that. The borrower's most recent actual payment occurred in November 2017. In April 2019, they were already 17 months overdue. 
The lender has restructured their loan so they can stay in their home, and the loan age has been rolled back from ~145 to 26. Then after a month, it got exited as a healthy payoff.

So, if I define defaults based on the final code, then this loan would be healthy. On the other hand, if I define them based on the delinquency history, then this one will be considered as a default.

Once I've completed my labeling code, test it for this loan. If it calls it healthy, then my definition is surely too restrictive.
Full performance dataset: 3,012,061 records, 50,000 loans. 48,681 are closed (97%). RA (foreclosure) occurs 20,987 times. Status codes go 00–98 plus RA and XX, total 
of 101 different values. Alphabetic values in a numeric-looking column - conversion to numeric would have dropped all foreclosures quietly.



Definition B 
Ever 180+ days delinquent: 6,553 out of 50,000 loans, so the default rate is 13.1%. This seems relatively high, but the 2007 vintage year was also one of the worst in history. The loans in question were originated when house prices were highest and then experienced the housing market crash almost right away. On average in normal years, the default rate is between 1% and 3%. A default rate of 13% is reasonable, therefore. Moreover, in such a case, the class imbalance will be 13% instead of 1% which is always much easier for modeling. 

I analyzed 3 label definitions on 50,000 loans.

B) Ever 180+ days delinquent, I received 6,553 defaults, or 13.1%.

A) Loans with zero balance and code 02, 03 or 09, I received 4,261 defaults, or 8.5%

The union of the two definitions gave 6,870 defaults, or 13.7%.

Definition B already covers almost all definition A cases. There were only 317 extra cases in the addition. So, roughly 93% of the credit events were 180+ days delinquent before. It makes sense, since generally, one needs to miss several payments to experience foreclosure or something similar.


Decision: My choice would be a combination of both definitions. There’s no cost to me in adding those additional 317 observations, and it helps catch those marginal cases, which I suspect to be early short-sales and other similar situations. Also, it provides me with a clear definition of default – the loan is classified as defaulted when it got into serious delinquency or ended up with a bad outcome.

Test Case – F07Q10000581: This loan is classified as a default according to Definition B. This classification seems to be correct because the loan was in delinquency for 17 months and therefore definitely should be considered as a default case even though it has a “clean” exit code.

Censoring and 24 Month Window Problem
Observation times of the loans vary widely. Median of observation period is 46 months, 25th percentile is 25 months, maximum is 230 months. The problem is that 14-month refinancing loan and 15-year fully paying loan are equally classified as “no default”, although in reality only one loan was able to prove its survival potential.
I chose to work with a performance period of 24 months.
If a loan defaulted within 24 months, it was coded as 1.
If the loan survived for 24 months without default, it was coded as 0.
If the loan exited early from the observation period, it was removed.
This leaves out 11,321 loans, 22.6% of the sample size, and keeps 38,679 loans.
That is quite a big portion of the dataset, but it seems to be a necessity. The vast majority of 11,321 observations are 2008 and 2009 refinances. Such loans are, presumably, better in terms of credit on average since the good credit history is a requisite to refinancing in the first place. Otherwise, by keeping these observations as no-defaults, I will give a false impression of high FICO score being very protective.
Another way to tackle the issue is survival analysis. Statistically, it would be the most precise way to do that because it takes into account different lengths of observations directly. However, it will require a completely different modeling paradigm and won't fit into the AUC/SHAP narrative.



### Window choice: tested 24 vs 36 months
I analyzed two different performance windows, one 24-month and another 36-month.

In the case of the 24-month window, I kept 38,679 loans and I detected 2,015 defaults. This corresponds to a default rate of 5.2%.

On the other hand, using the 36-month window, I kept 31,858 loans and found 3,616 defaults. In this case, the default rate is 11.4%.

This means that the 36-month window detects 80% more defaults. It makes perfect sense since year 3 is when the 2007 vintage broke down. The loans that were originated during the first half of 2007 would reach the financial crisis during months 20 to 45, respectively.
For the model, I opted to use 36 months. This would imply giving up more loans due to censoring; 36% of the initial sample against 24% of the shorter one. However, I believe that this is a worthwhile trade-off since an 11.4% default rate provides a far more interesting modeling exercise than 5.2% and using 24 months would miss a major chunk of the crisis period.

The limitations section will include one such as: Even 36 months does not cover all defaults. The total default rate is 13.7%.

Alignment of indices 
While constructing the 36 months dataset, I encountered a small pandas problem where the size of my output was less than expected. While I had 49,972 loans in defaulted_36 and 50,000 loans in keep, after the filtering process, I got 31,830 loans instead of 31,858.
The problem was due to the alignment of indices. The pandas aligns the two datasets based on their indices and only includes those rows which exist in both of them. This is a very subtle error because not only does it not produce any error, it doesn’t give any warning either.
Since the 28 loans which were missed had no records about performance during the 36 months period, we can safely ignore them from our calculations.
The final dataset consists of 31,830 loans with 3,616 defaults. The default rate is 11.4%.


### Baseline logistic regression

The base logistic regression model had test AUC of 0.816.

The model includes a total of 83 features: 10 numerical features and 73 one hot encoded features. I trained the model using 24,892 loans and used 6,224 for validation in a stratified split to ensure the default rate is the same in both sets.

The model features were standardized as it was required in order for the model to converge correctly. Importantly, I ensured that the model is fitted only using the training set so that the test data does not affect the process and there is no leakage from test into the model.

I also added `class_weight="balanced"` to the model as about 11% of the loans are defaults and without weighing the model will probably predict no default too often.

An AUC of 0.816 is quite high compared with the average 0.65 to 0.75 for origination only models. The drawback, of course, is that this is 2007 vintage model with 11% default rate and it is easier to separate the two classes than usual.

### What the model learned

CLTV, Interest Rate, Original UPB, and Florida emerged as the most powerful risk factors.

The Coefficient of CLTV was +0.65. Essentially, the lower the equity that the individual has in the home, the smaller is the buffer in case prices drop. Moreover, this increases the likelihood of walking away from the loan if the value of the home is less than the balance owed.

The Coefficient of Interest Rate is +0.38. However, I wouldn't consider this factor causal because the interest rate is dependent on the level of risk that the lender assigns to the borrower in the loan origination process.

The Coefficient for Original UPB is +0.36; hence, loans with larger balances had a higher risk of defaulting.

The Coefficient for Florida is +0.28; this was expected because Florida was one of the states where the housing bubble had the most damaging effects.

The most effective protective factors are FICO, Number of Borrowers, Texas, Vermont, and Purchase vs Refinance.

FICO had the coefficient of -0.73, which made this the strongest protective factor for the loan portfolio. High FICO correlated with low probability of default.

The number of borrowers was -0.40. Two borrowers ensure that even if one person loses their job there will be another income source.

Texas had the coefficient of -0.23 and Vermont was -0.30. The thing is that neither Texas nor Vermont had any sort of bubble like Florida did back in those days.

Purchase vs Refinance had the coefficient of -0.19. This is quite intriguing as well because back in 2007 a lot of cash out refinancing was simply equity stripping when house prices were at the peak.

What needs to be understood is the fact that FICO with -0.73 and CLTV with +0.65 are almost equally strong. People always talk about the credit score and its importance in determining the credit risk, yet the borrower's equity position was almost as important for this portfolio.

Coefficients are directly comparable due to standardization of numeric variables.

### Threshold choice

The model provides probabilities, and thus a lending decision is made based on some threshold. To decide what threshold works best, I performed two experiments on the test set consisting of 709 defaults.

Using the 0.50 threshold, the model detected 543 defaults and missed 166. At the same time, it rejected 1,550 customers who turned out to be good borrowers.

Using the 0.70 threshold, the model detected 355 defaults and missed 354. The number of good borrowers who were incorrectly rejected fell to 609.

Thus, the increase in the threshold resulted in reducing false rejections by about 940 customers, at the expense of letting 188 more defaults pass. While precision increased from 0.26 to 0.37, recall decreased from 0.77 to 0.50. This outcome is predictable, since precision and recall are usually opposites of each other.

I decided to use the 0.50 threshold. The cost of a default is usually higher than that of losing a customer who should have been accepted. Assuming approximate figures of about $40,000 per default and $2,000 per incorrectly rejected good borrower, the 0.50 threshold looks much better.
It is crucial to emphasize that the cutoff value cannot be set by the model itself. It is determined by the ratio of the costs of the borrower's default and rejection. Therefore, the determination of the cutoff level is a business decision, not a modeling one.

Another noteworthy aspect was that the model accuracy at the 0.50 cutoff equals just 0.72. However, this rate is lower than the one for the constant predictor (88.6%) which predicts that no borrowers will default. Thus, it can serve as the most evident case against using accuracy as an evaluation metric for unbalanced classes.



### XGBoost vs logistic regression

Then I compared XGBoost to logistic regression to see if the complex model performs better than the simpler one.

XGBoost with 300 trees, depth 4, learning rate of 0.1, and `scale_pos_weight` = 7.8 achieved test AUC of 0.813.

Logistic regression achieved 0.816.

Thus, there is little difference between them. Difference of 0.003 is insignificant enough so that I cannot claim any difference in performance. XGBoost did not discover any relations that were not found by the linear model, suggesting that this dataset is mostly characterized by linear relations with very few feature interactions.

Given this, I decided to use logistic regression for production. The performance is similar, but the simplicity and interpretability is crucial for lending since it is necessary to provide an explanation in case of adverse action notice.

There is no point in increasing the complexity of the model if it does not improve its performance.
The minor implementation detail is that XGBoost is fit on the original unscaled features. As the tree algorithms perform splits according to thresholds, the scale does not matter. StandardScaler is used only for logistic regression.


### Fairness and disparate impact

The first issue with using this dataset is that there are no race, gender, age or income information. Protected attributes are not provided in the public data from Freddie Mac, so the direct test of discrimination or disparate treatment is impossible.

The geographical location can be considered as the proxy attribute as location could be correlated with race, income, etc. The main concern is the disparity in the false positive outcomes, which means that the borrowers will repay their debts, but are classified by the model as bad risks.

Considering the states with at least 50 observations, Oklahoma has the rate of false positive cases equal to 6.8%, Texas – 8.5% and Virginia – 11.3%. On the other hand, California has 41%, Arizona – 51%, Nevada – 55% and Florida – 57%.

That is almost an eight fold difference. A Florida borrower who would have repaid was flagged as risky 57% of the time, while an Oklahoma borrower in the same situation was flagged around 7% of the time.

The false negatives were almost the exact reverse. For the states with at least 20 cases, for example, the number was 8% for Florida, 16% for Arizona, 18% for California, and 68% for Texas.

In other words, the model was very tough in those states most affected by the housing bubble and quite easy in others.

Why would such a thing happen? The simple answer is that the model has learned an actual pattern. Florida, Nevada, Arizona, and California actually had very high default rates in 2007. Race never plays a part in the decision process of the model, but geography and demographics are still correlated in real life. That means that geographic factors can be used to generate disparate impact even though the model does not ever use protected attributes explicitly.

This is precisely what disparate impact is all about. A decision procedure can be completely neutral at first glance but produce very different results for different groups. This is the kind of issue that needs to be considered in a fair lending review.

The tricky thing is that here, there really is a conflict between accuracy and fairness. The problem is not in the prediction being incorrect in any sense. If I want to make these geographical differences smaller, I am going to have to make the predictions less accurate. This is a policy decision, not a question the model can answer.

The key conclusion is that while one AUC measure tells me about the quality of default separation, it does not tell me whether this model is safe to be used in practice on humans.

Another important note is the false negative rate of Texas. Only 22 people defaulted in the test sample, thus this statistic is very unstable. Florida, which had 110 defaulters and 393 non defaulters, is a much better comparison point.




### Out-of-time validation: 2007 model on 2015 vintage

In addition, I tried the model on an entirely different vintage. I applied the 2015 vintage through the same pipeline with 50,000 loans and roughly 3.47M performance observations and then scored it using the model created using the 2007 dataset.

And the results were rather interesting.

The AUC decreased from 0.816 for the 2007 dataset to 0.758 for the 2015 dataset. This means that there is a decrease of 0.058 but the model still gives relatively good rank order predictions. The features that the model discovered, such as the importance of low FICO score and high CLTV on the default probability, were relevant even beyond the 2007 crisis period.

The real problem was with calibration.
The model predicted an average risk of about 10.2%, whereas the actual average risk was merely 0.61%. In other words, the model was overestimating the risk by 17 times.

In essence, the model was able to learn the risk dependencies from 2007 fairly well; however, the model also learned the exceptionally high default risk for 2007 and took it along for 2015. Thus, even though the model may be employed to order customers according to their risk, its predictions can no longer be trusted as accurate without recalculation.

Would I use the model as it is? No. First, I would recalculate the probabilities, although the ranking transfers fairly well.

Also, there is one more amusing thing with the `CHANNEL_T` feature – it appears in the 2007 data but is absent in the 2015 data set altogether. I added a new zero column for it and reordered the features.
This gap actually does mean something. Third party origination was an important factor for mortgages in 2007 and was a component of many of the poor quality mortgages that were made that year. Another indicator that the mortgage market was different in the latter vintage is that the variable essentially goes away by 2015.

### Calibration


Calibration curves for both vintage years plotted (figures/calibration.png).

2015 out-of-time: almost flat. Loans predicted to be at 20% of default are in reality at 1%; predicted at 75%, defaulted at 9%. Clearly confident about the wrong things.

2007 in-time: increases with predicted probability but still far from the diagonal all the way through. Predicted 90% = observed 54%. Predicted 55% = observed 15%.

So the model is miscalibrated even in-time, not just out-of-time. Reason: class_weight="balanced" - up-weighting of the minority class causes systematic overprediction of probabilities. Trade-off everybody knows, but is invisible if you only consider AUC.
Correct interpretation: good ranker but poor probability estimator, in-time and out-of-time. Can be used for triage (organize the portfolio, review top decile of loans). Cannot be used for pricing without additional calibration by isotonic regression or Platt scaling using a hold-out sample.

Note: 2015 curve drops in the last bin. With only 268 defaults in 10 bins, the most extreme bins will be noisy.