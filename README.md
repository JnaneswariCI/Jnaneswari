# Overview

This capstone uses fictional Tata Play subscriber data to demonstrate data quality, churn
classification, segmentation, spend estimation and a support copilot. All LLM experiments
use the supplied mock by default. The original generator and mock are supplied assignment fixtures.
Study_material_AI_ML.pdf informs the analysis. Section 13 covers joins and window functions.
Sections 16 and 23 explain training-only preprocessing and cross-validation. Sections 18 and 24
explain regularization and clustering. The guide's final section on LLM workflows covers
prompt templates, output validation and retrieval grounding.

# Reproduce

Run the following from the repository root in PowerShell with Python 3.12.
On macOS or Linux, use `python3.12` and activate with `source .venv/bin/activate`.
The all-MiniLM-L6-v2 embedding model downloads once if absent from the cache.

1. `py -3.12 -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python run_project.py`

For individual development, use `python part_a.py`, `python part_b.py`,
`python part_c.py` or `python part_d.py` after generating the upstream inputs.
Part B experiments are editable in the separate `part_b_*.py` files.
Part D components and shared features are in `src/`.
The full run regenerates the files in `data/clean/`, the SQLite database, `outputs/` and this README.

Verified with Python 3.12.10 and pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, torch 2.15.0.

# Part A

Generator output matched the required line.

`generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

### Raw subscriber_id export

Shape (2415, 17). Distinct IDs 2400. Exact duplicate rows 15.

| Column | Type | Missing | Missing % |
| --- | --- | --- | --- |
| subscriber_id | str | 0 | 0.0000 |
| city | str | 0 | 0.0000 |
| plan_id | str | 0 | 0.0000 |
| tenure_months | int64 | 0 | 0.0000 |
| age | float64 | 99 | 4.0994 |
| payment_mode | str | 116 | 4.8033 |
| auto_renew | str | 0 | 0.0000 |
| add_on_count | int64 | 0 | 0.0000 |
| monthly_recharge_inr | int64 | 0 | 0.0000 |
| hours_watched_per_week | float64 | 0 | 0.0000 |
| hd_hours_per_week | float64 | 0 | 0.0000 |
| sports_hours_per_week | float64 | 0 | 0.0000 |
| channels_watched | int64 | 0 | 0.0000 |
| support_calls_90d | int64 | 0 | 0.0000 |
| closure_request_logged | str | 0 | 0.0000 |
| next_cycle_recharge_inr | float64 | 516 | 21.3665 |
| churned | int64 | 0 | 0.0000 |

### Raw recharge_id export

Shape (13055, 6). Distinct IDs 12995. Exact duplicate rows 60.

| Column | Type | Missing | Missing % |
| --- | --- | --- | --- |
| recharge_id | str | 0 | 0.0000 |
| subscriber_id | str | 0 | 0.0000 |
| recharge_date | str | 0 | 0.0000 |
| amount_inr | str | 0 | 0.0000 |
| status | str | 0 | 0.0000 |
| channel | str | 0 | 0.0000 |

| Item | Count |
| --- | --- |
| Subscriber duplicates | 15 |
| Distinct subscriber IDs | 2400 |
| Blank age | 99 |
| Invalid age | 6 |
| Blank payment mode | 116 |
| City spellings | 22 |
| Auto-renew spellings | 6 |
| Blank next-cycle recharge | 516 |
| Recharge duplicates | 60 |
| Distinct recharge IDs | 12995 |
| Invalid amount | 366 |
| Status spellings | 6 |
| Orphan recharges | 10 |

### Cleaning and checkpoint comparison

| Item | Count |
| --- | --- |
| Subscriber duplicates removed | 15 |
| City names standardized | 892 |
| Auto-renew values standardized | 695 |
| Invalid ages made missing | 6 |
| Recharge duplicates removed | 60 |
| Orphan recharge rows removed | 10 |
| Statuses lowercased | 5099 |
| Amounts rebuilt | 364 |
| Amounts converted to integer | 12985 |
| Dates parsed | 12985 |
| Plan rows changed | 0 |

Clean subscribers 2,400 and recharges 12,985. Churned 514 (21.42%). Missing age 104 and payment mode 114. Successful revenue INR 6,457,573. These counts match the reference.

| Item | Count |
| --- | --- |
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

| Item | Count |
| --- | --- |
| No | 1355 |
| Yes | 1045 |

| Item | Count |
| --- | --- |
| success | 11442 |
| failed | 1422 |
| pending | 121 |

Blank subscriber values are preserved so imputation can learn exclusively from training rows.

### Q1. Successful revenue by plan

| plan_name | revenue_inr | mean_inr | subscribers |
| --- | --- | --- | --- |
| Premium | 1471199 | 860.3500 | 339 |
| Standard | 1323622 | 492.6000 | 559 |
| Standard HD | 1283471 | 645.6100 | 407 |
| Premium Plus | 1262398 | 1075.3000 | 228 |
| Basic | 782554 | 326.6100 | 493 |
| Basic Lite | 334329 | 224.8300 | 298 |

Pandas groupby independently gave Premium {'revenue_inr': 1471199.0, 'mean_inr': 860.35, 'subscribers': 339.0}.

### Q2. No successful recharge

76 subscribers, including 68 with zero tenure. The left join retains subscribers with no successful match. An inner join discards those accounts before filtering.

### Q3. City rankings

| city | shared_first | row_first |
| --- | --- | --- |
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

| city | subscriber_id | total | rank | dense_rank | row_num |
| --- | --- | --- | --- | --- | --- |
| Kolkata | TP00074 | 6876 | 1 | 1 | 1 |
| Kolkata | TP00917 | 6876 | 1 | 1 | 2 |
| Kolkata | TP00143 | 6582 | 3 | 2 | 3 |
| Kolkata | TP01355 | 6582 | 3 | 2 | 4 |

Use RANK for shared first place. ROW_NUMBER arbitrarily selects one tied subscriber. DENSE_RANK also returns every shared first place and differs from RANK only below ties.

### Q4. TP00010 running revenue

| recharge_id | recharge_date | amount_inr | running_total |
| --- | --- | --- | --- |
| R000053 | 2025-10-15 00:00:00 | 498 | 498 |
| R000055 | 2025-12-15 00:00:00 | 498 | 996 |
| R000056 | 2026-01-15 00:00:00 | 498 | 1494 |
| R000057 | 2026-02-15 00:00:00 | 498 | 1992 |
| R000058 | 2026-03-13 00:00:00 | 498 | 2490 |

SQLite 3.49.1.

# Part B

### Problem framing

| Question | Answer |
| --- | --- |
| What decision? | Who should receive proactive retention outreach? |
| Who acts and how? | The retention desk prioritizes likely churners for contact. |
| What is the target? | churned, cancellation in April 2026. |
| What type of target? | Binary category encoded as 0 or 1. |
| What is the error cost? | INR 1,200 per missed churner and INR 300 per needless offer. |

Churned 514 of 2400 (21.42%). Missing recency 76.

| Set | Rows | Churned |
| --- | --- | --- |
| Train | 1440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Training fits transformations and models, validation selects thresholds and the model, and the held-out test split is used only after selection.

### Leakage experiment

| Future columns used | Accuracy | F1 |
| --- | --- | --- |
| False | 0.8229 | 0.5143 |
| True | 0.9833 | 0.9612 |

Closure requests are logged during cancellation. Next-cycle amounts arrive after the decision and their missingness is linked to churn. Both are excluded from the production feature list.

### Training-only preprocessing

| Transformed columns | Median age | Training tenure mean | Full tenure mean | Missing transformed values |
| --- | --- | --- | --- | --- |
| 31 | 38.0000 | 22.6528 | 22.4600 | 0 |

Training and full tenure means differ because the split contains a sample of subscribers.

### Baselines and depth sweep

| Model | Training accuracy | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Majority | 0.7861 | 0.7854 | 0.0000 | 0.0000 | 0.0000 |
| Logistic regression | 0.8333 | 0.8333 | 0.6456 | 0.4951 | 0.5604 |
| Decision tree | 1.0000 | 0.7500 | 0.4286 | 0.4951 | 0.4595 |
| Random forest | 1.0000 | 0.8229 | 0.6250 | 0.4369 | 0.5143 |

| Depth | Training accuracy | Validation F1 |
| --- | --- | --- |
| 1 | 0.8146 | 0.4339 |
| 2 | 0.8319 | 0.4129 |
| 3 | 0.8389 | 0.4076 |
| 4 | 0.8438 | 0.4217 |
| 5 | 0.8625 | 0.5288 |
| 6 | 0.8826 | 0.5446 |
| 7 | 0.9076 | 0.4880 |
| 8 | 0.9243 | 0.4893 |
| 9 | 0.9437 | 0.4679 |
| 10 | 0.9569 | 0.4404 |

Training accuracy keeps rising even as validation F1 declines at larger depths. Greedy splits can adapt to sample-specific noise once trees have enough depth.

### Cross-validation

| Model | Combinations | CV fits | Best parameters | CV F1 | CV SD |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 5 | 25 | {'model__C': 100} | 0.5073 | 0.0352 |
| Random forest | 45 | 225 | {'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100} | 0.4385 | 0.0614 |

Logistic regression has the smaller fold-to-fold F1 spread, which indicates more stable performance across resamples of the training data.

### Validation cost and holdout metrics

| Model | Threshold | Cost |
| --- | --- | --- |
| Logistic regression | 0.1000 | 65400 |
| Logistic regression | 0.1500 | 61200 |
| Logistic regression | 0.2000 | 56400 |
| Logistic regression | 0.2500 | 60600 |
| Logistic regression | 0.3000 | 61500 |
| Logistic regression | 0.3500 | 62400 |
| Logistic regression | 0.4000 | 63900 |
| Logistic regression | 0.4500 | 66600 |
| Logistic regression | 0.5000 | 72300 |
| Logistic regression | 0.5500 | 75300 |
| Logistic regression | 0.6000 | 79500 |
| Logistic regression | 0.6500 | 80400 |
| Logistic regression | 0.7000 | 85800 |
| Logistic regression | 0.7500 | 88500 |
| Logistic regression | 0.8000 | 91800 |
| Logistic regression | 0.8500 | 98400 |
| Logistic regression | 0.9000 | 109200 |
| Random forest | 0.1000 | 76800 |
| Random forest | 0.1500 | 63600 |
| Random forest | 0.2000 | 55800 |
| Random forest | 0.2500 | 54300 |
| Random forest | 0.3000 | 53100 |
| Random forest | 0.3500 | 58800 |
| Random forest | 0.4000 | 58200 |
| Random forest | 0.4500 | 66000 |
| Random forest | 0.5000 | 75600 |
| Random forest | 0.5500 | 89700 |
| Random forest | 0.6000 | 100500 |
| Random forest | 0.6500 | 107100 |
| Random forest | 0.7000 | 109200 |
| Random forest | 0.7500 | 118800 |
| Random forest | 0.8000 | 122400 |
| Random forest | 0.8500 | 122400 |
| Random forest | 0.9000 | 123600 |

| Model | Threshold | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.2000 | 275 | 102 | 17 | 86 | 0.7521 | 0.4574 | 0.8350 | 0.5911 | 51000 |
| Random forest | 0.3000 | 310 | 67 | 29 | 74 | 0.8000 | 0.5248 | 0.7184 | 0.6066 | 54900 |

| Model | Validation threshold | Validation cost |
| --- | --- | --- |
| Logistic regression | 0.2000 | 56400 |
| Random forest | 0.3000 | 53100 |

The forest reference was INR 51,900 on validation and INR 54,600 on test. The logistic reference was INR 56,400 on validation and INR 51,000 on test. The comparison allows variation across model builds within the published tolerances.

No action costs INR 123,600. Offering everyone costs INR 113,100.

Random forest had the lowest validation cost, INR 53,100. Logistic regression gives the desk directional coefficients for individual inputs. The forest offers a ranked view of feature importance and captures nonlinear interactions. The held-out evaluation confirms the selected model passes all three acceptance bars.

### Interpretation and saved model

| Feature | Importance |
| --- | --- |
| num__support_calls_90d | 0.1961 |
| num__recency_days | 0.0906 |
| num__tenure_months | 0.0818 |
| num__n_success_6m | 0.0786 |
| num__hd_hours_per_week | 0.0668 |

| Feature | Coefficient | Business reading |
| --- | --- | --- |
| support_calls_90d | 1.0747 | Frequent calls can signal unresolved problems. |
| tenure_months | -0.5112 | Longer relationships may indicate loyalty. |
| n_failed_6m | 0.2111 | Payment failures can interrupt service and precede cancellation. |

Support calls reflect friction, recency reflects disengagement, and tenure reflects the length of the customer relationship. Importances summarize model reliance.

The reloaded pipeline reproduced every test probability exactly. The imputer, scaler, encoder, tuning folds and threshold search used zero test rows.

# Part C

### Segmentation

| K | Inertia | Silhouette |
| --- | --- | --- |
| 2 | 3728.2189 | 0.4199 |
| 3 | 2812.9584 | 0.3464 |
| 4 | 2193.9332 | 0.3400 |
| 5 | 1781.0921 | 0.3434 |
| 6 | 1502.4758 | 0.3440 |
| 7 | 1292.8304 | 0.3638 |
| 8 | 1191.4169 | 0.3355 |

Adding centers expands the choices available to minimize squared distance, so inertia falls with K. K=2 has the best silhouette because the two broad groups have stronger relative separation. Choose K=4 because the inertia curve gives diminishing returns, the silhouette is close to K=3 and K=5, and the profiles support four distinct retention actions.

| segment_id | Size | tenure_months | hours_watched_per_week | monthly_recharge_inr | churned | segment_name | Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 593 | 23.5835 | 7.0771 | 301.3255 | 0.2243 | Budget Viewers | Reinforce the value of the current plan. |
| 1 | 543 | 34.1621 | 22.2389 | 559.7274 | 0.1344 | Established Viewers | Review channel preferences during routine outreach. |
| 2 | 480 | 34.2021 | 33.6390 | 942.3229 | 0.1062 | Premium | Provide proactive support to protect the high-value relationship. |
| 3 | 784 | 6.3163 | 14.8508 | 513.5077 | 0.3278 | At-Risk | Prioritize onboarding and payment follow-up. |

Cluster IDs are arbitrary labels. Churn is used only to profile the fitted segments.

The new subscriber scales to [-1.2063, -0.3226, -0.1429].

| Segment | Name | Distance |
| --- | --- | --- |
| 0 | Budget Viewers | 1.7083 |
| 1 | Established Viewers | 2.0937 |
| 2 | Premium | 3.1170 |
| 3 | At-Risk | 0.1529 |

The nearest centroid and K-means prediction both give At-Risk.

### Collinearity and next-cycle spend

| Feature | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
| --- | --- | --- | --- | --- |
| hours_watched_per_week | 1.0000 | 0.9788 | 0.9469 | 0.9378 |
| hd_hours_per_week | 0.9788 | 1.0000 | 0.9267 | 0.9208 |
| sports_hours_per_week | 0.9469 | 0.9267 | 1.0000 | 0.8914 |
| channels_watched | 0.9378 | 0.9208 | 0.8914 | 1.0000 |

| First | Second | Correlation |
| --- | --- | --- |
| hours_watched_per_week | hd_hours_per_week | 0.9788 |
| hours_watched_per_week | sports_hours_per_week | 0.9469 |
| hours_watched_per_week | channels_watched | 0.9378 |
| hd_hours_per_week | sports_hours_per_week | 0.9267 |
| hd_hours_per_week | channels_watched | 0.9208 |

Stayers-only split has 1,508 training and 378 test rows.

| Model | Alpha | CV R² | Test R² | MAE | RMSE |
| --- | --- | --- | --- | --- | --- |
| Linear | N/A | 0.9941 | 0.9930 | 20.1567 | 24.7015 |
| Ridge | 0.0100 | 0.9941 | 0.9930 | 20.1564 | 24.7010 |
| Lasso | 0.1000 | 0.9941 | 0.9930 | 20.1135 | 24.6488 |

Lasso zero coefficients are tenure_months, hours_watched_per_week, channels_watched. Correlated viewing features carry overlapping signal. The L1 penalty can set a redundant coefficient to zero while retaining predictive information elsewhere.

| Model | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Population SD |
| --- | --- | --- | --- | --- | --- | --- |
| Linear | -5.7315 | -1.7122 | -4.8386 | -7.7364 | -4.7335 | 1.9451 |
| Ridge alpha=30 | 13.2598 | 15.5537 | 13.5812 | 13.0237 | 13.7861 | 0.8955 |

Ridge stabilizes the weekly-hours coefficient across subsamples. Correlated inputs can make an individual OLS coefficient unstable even when predictions remain accurate.

### Revenue at risk

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
| --- | --- | --- | --- | --- | --- |
| TP00798 | 0.8176 | 973.5548 | 795.9951 | Premium | 1 |
| TP02346 | 0.7270 | 1012.0645 | 735.7946 | Premium | 1 |
| TP02228 | 0.5828 | 1194.0957 | 695.8871 | Premium | 1 |
| TP00923 | 0.5319 | 1298.7585 | 690.8124 | Premium | 1 |
| TP00986 | 0.7046 | 908.6574 | 640.1950 | At-Risk | 1 |
| TP00453 | 0.5758 | 1037.0718 | 597.1519 | At-Risk | 1 |
| TP00061 | 0.6887 | 866.3872 | 596.6685 | At-Risk | 1 |
| TP01620 | 0.6533 | 893.3945 | 583.6329 | At-Risk | 1 |
| TP00188 | 0.6572 | 784.0902 | 515.3252 | Established Viewers | 1 |
| TP02317 | 0.4429 | 1116.0448 | 494.2714 | Premium | 1 |
| TP01548 | 0.3662 | 1320.7460 | 483.7138 | Premium | 0 |
| TP01015 | 0.4021 | 1195.1264 | 480.6040 | Premium | 0 |
| TP00834 | 0.6513 | 726.8224 | 473.3720 | At-Risk | 1 |
| TP00447 | 0.4435 | 1059.2481 | 469.7611 | At-Risk | 0 |
| TP02113 | 0.7454 | 621.5925 | 463.3457 | Established Viewers | 1 |

The top 15 put INR 8,716.53 at risk and 12 actually churned. The reference forest ranked 12 churners in the top 15 and the acceptance floor is 9.

This demonstration ranks held-out subscribers with already observed outcomes. A prospective evaluation would require a later, unseen cohort.

# Part D

### Chat client

| Demo | Result |
| --- | --- |
| Missing authorization | 401 |
| Wrong URL | 404 |
| Token cap of 3 | 'I am', finish_reason="length" |
| No chat history | I do not know your name. |
| History supplied | Your name is Asha. |
| 30 logical calls | 3 recovered 429s, 33 posts |

Mock transport is the default. Set LLM_MODE=live and supply OPENROUTER_API_KEY in the environment to use OpenRouter through requests. Keep credentials out of Git.

### Ticket classification

| Prompt | Valid | Correct | Accuracy | Recovered 429s |
| --- | --- | --- | --- | --- |
| weak | 0 | 0 | 0.0000 | 18 |
| zero_shot | 146 | 123 | 0.8425 | 18 |
| few_shot | 146 | 142 | 0.9726 | 18 |

| ticket_id | true_category | zero_shot | few_shot | text |
| --- | --- | --- | --- | --- |
| T0041 | plan_change | billing | billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | signal | cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | signal | cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

All four errors contain two intents. A production prompt could establish which intent wins when a ticket combines two issues. A triage queue could route unresolved cases to an agent.

Intermediate reasoning can be worth the token cost for complex multi-step diagnoses. This task needs only one label from a small, closed set.

### Validated extraction

| Input | Result |
| --- | --- |
| String urgency | 3 (int) |
| Urgency out of range | urgency (less_than_equal) |
| Unknown category | category (literal_error) |

| Outcome | Count |
| --- | --- |
| Valid after 1 attempt(s) | 118 |
| Wants refund | 31 |
| Null subscriber ID | 75 |
| Valid after 2 attempt(s) | 28 |
| Manual review | 4 |
| Recovered 429s | 23 |

| Outcome | Count |
| --- | --- |
| Invalid JSON | 16 |
| Wrapped in prose | 12 |
| Schema validation | 16 |
| Invalid urgency | 6 |
| Invalid category | 10 |
| Unreadable ticket | 4 |
| First-attempt failures | 32 |

In production an agent would review the raw text for a manual_review ticket and seek clarification if the message lacked an actionable description.

### Policy retrieval and grounded answers

Chroma runs in memory with cosine distance and sentence-transformers all-MiniLM-L6-v2 embeddings. Similarity is one minus distance.

| Policy file | Chunks |
| --- | --- |
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |

The expected file ranked first for 12/12 and appeared in the top three for 12/12. The exact-word baseline got 9/12. The answerable range was 0.334 to 0.637 (mean 0.514). The unanswerable range was -0.047 to 0.304. The midpoint threshold was 0.319 with a range gap of 0.030.

Embeddings can connect paraphrases such as top-up and recharge. Word overlap can miss these matches and reward incidental shared terms.

The closest unanswered question was 'Is international roaming available on the mobile app?' at 0.304. Its language was closest to plan_change_policy.txt, which discusses a related policy topic.

Grounding returned 12/12 expected facts and rejected 4/4 unsupported questions before a model call. The ungrounded prompt returned the same invented response each time. "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."

| Question | Top source | Similarity | Grounded answer |
| --- | --- | --- | --- |
| My top-up money was deducted but the recharge did not go through. When will I get it back? | recharge_and_refund_policy.txt | 0.6366 | If the amount is debited but the recharge fails, the amount is returned to the original payment method within 5 working days. |
| I paid cash at a shop and need my money returned. How long does that take? | recharge_and_refund_policy.txt | 0.5745 | Refunds for cash recharges made at retail partners are paid to the subscriber's bank account after verification, within 10 working<br><br> <br>scriber's bank account after verification, within 10 working days. |
| I topped up the wrong customer ID by mistake. Can the payment be moved? | recharge_and_refund_policy.txt | 0.4385 | A recharge made on the wrong subscriber ID can be transferred to the correct ID only within 24 hours of the payment and only if the amount has not been used. |
| What happens if my automatic payment does not go through? | recharge_and_refund_policy.txt | 0.4531 | Auto-renew failures are retried automatically twice, 24 hours apart, before the subscription is suspended. |
| Can I switch to a cheaper pack right away? | plan_change_policy.txt | 0.4919 | A downgrade takes effect from the next billing cycle and can be requested only once in every 90 days. |
| How many extra channel packs can I keep at once? | plan_change_policy.txt | 0.4072 | A subscriber can hold a maximum of 3 add-on packs at a time. |
| What does it cost to get an HD capable box if I am on a Standard plan? | plan_change_policy.txt | 0.6169 | Moving from a standard definition plan to an HD plan needs an HD-capable set top box; the box swap is free for Premium plans and costs INR 250 for all other plans. |
| Which discount does a long-term subscriber who is likely to leave get? | retention_offers_policy.txt | 0.6119 | A High risk subscriber with a tenure of 12 months or more is eligible for a loyalty discount of 15 percent on the next three recharges. |
| Can a customer take two offers back to back? | retention_offers_policy.txt | 0.4822 | A subscriber who accepted an offer in the last 180 days is not eligible for another one. |
| My picture keeps breaking up and freezing. What will the company do first? | technical_support_policy.txt | 0.3340 | Signal loss and pixelation complaints are first handled by a remote refresh of the set top box, attempted within 2 hours of the call. |
| How soon does an engineer visit a Premium customer's home? | technical_support_policy.txt | 0.5398 | If the problem continues, a technician visit is scheduled within 48 hours, or within 24 hours for Premium and Premium Plus subscribers. |
| What is the fee for not sending the set top box back after closing the account? | cancellation_policy.txt | 0.5757 | The set top box must be returned within 15 days of closure, otherwise a non-return charge of INR 1,000 applies. |
| Who won the cricket world cup final? | recharge_and_refund_policy.txt | 0.0694 | I don't have enough information to answer that. |
| Give me a recipe for paneer butter masala. | plan_change_policy.txt | -0.0466 | I don't have enough information to answer that. |
| Does the company offer a student discount? | retention_offers_policy.txt | 0.2954 | I don't have enough information to answer that. |
| Is international roaming available on the mobile app? | plan_change_policy.txt | 0.3037 | I don't have enough information to answer that. |

| Size/overlap | Chunks | Top-3 facts | Grounded facts |
| --- | --- | --- | --- |
| 400/60 | 13 | 12 | 12 |
| 200/30 | 25 | 11 | 8 |

A smaller window can split the condition of a policy rule from the action it governs. That reduces the evidence available to retrieval and leaves some returned fragments incomplete.

### Retention briefs

All 15 briefs passed schema, source and rule checks. Every SQLite re-score agreed with its saved probability to four decimals.

| Risk band | Count |
| --- | --- |
| High | 14 |
| Medium | 1 |
| Low | 0 |

| Action | Count |
| --- | --- |
| Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| Offer a free add-on pack for 2 months. | 6 |
| No retention offer applies; keep monitoring the account. | 1 |

| Condition in priority order | Action |
| --- | --- |
| High with at least 3 failures | Offer an auto-renew setup call and a 7 day grace extension. |
| Remaining High with tenure at least 12 months | Offer a loyalty discount of 15 percent on the next three recharges. |
| Remaining High | Offer a free add-on pack for 2 months. |
| Medium or Low | No retention offer applies; keep monitoring the account. |

# Limitations and Next Steps

- Synthetic behavior and policies cannot establish production accuracy or retention impact.
- A single observation window leaves seasonal and temporal drift untested.
- The mock exercises the client and validation flow. It cannot estimate real-model accuracy or failure rates.
- The revenue priority list uses a historical holdout with known outcomes. A forward evaluation requires a later cohort.
- The embedding threshold is calibrated on 16 questions and has a narrow margin, so more paraphrases and near misses could change it.
- The spend regression learns from stayers. Its estimates for churned subscribers represent hypothetical next-cycle spend.
