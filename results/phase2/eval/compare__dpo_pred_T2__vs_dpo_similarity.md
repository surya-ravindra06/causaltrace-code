# test_mini: systems vs dpo_similarity

## dpo_pred_T2 (judged 776; ref judged 776)

| metric | subset | ref | system | diff | 95% CI | n |
|---|---|---|---|---|---|---|
| rubric | all | 0.7774 | 0.7823 | +0.0049 | [-0.0041, +0.0135] | 776 |
| rubric | explainer domains (no B&E) | 0.7772 | 0.7814 | +0.0042 | [-0.0047, +0.0135] | 726 |
| rubric | domain: Business & Economics | 0.7807 | 0.7948 | +0.0141 | [-0.0230, +0.0504] | 50 |
| rubric | domain: Engineering | 0.7826 | 0.7929 | +0.0103 | [-0.0106, +0.0310] | 108 |
| rubric | domain: Health Sciences & Medicine | 0.7659 | 0.7681 | +0.0023 | [-0.0184, +0.0231] | 181 |
| rubric | domain: Humanities & Arts | 0.7277 | 0.7362 | +0.0085 | [-0.0144, +0.0321] | 111 |
| rubric | domain: Life & Earth Sciences | 0.8086 | 0.7951 | -0.0135 | [-0.0361, +0.0078] | 107 |
| rubric | domain: Physical & Theoretical Sciences | 0.8275 | 0.8382 | +0.0107 | [-0.0048, +0.0266] | 110 |
| rubric | domain: Social Sciences | 0.7596 | 0.7676 | +0.0080 | [-0.0193, +0.0354] | 109 |
| cite_support_rate | all | 0.6968 | 0.6962 | -0.0006 | [-0.0169, +0.0160] | 775 |
| cite_support_rate | explainer domains (no B&E) | 0.7021 | 0.6988 | -0.0034 | [-0.0201, +0.0135] | 725 |
| grounded_sentence_rate | all | 0.5426 | 0.535 | -0.0076 | [-0.0207, +0.0056] | 776 |
| grounded_sentence_rate | explainer domains (no B&E) | 0.5471 | 0.5373 | -0.0099 | [-0.0236, +0.0040] | 726 |
| tool_calls | all | 3.25 | 3.2719 | +0.0219 | [-0.0309, +0.0747] | 776 |
| s2 | all | 2.5593 | 2.5966 | +0.0374 | [-0.0490, +0.1198] | 776 |
| serper | all | 0.6624 | 0.6585 | -0.0039 | [-0.1031, +0.0928] | 776 |
| browse | all | 0.0284 | 0.0168 | -0.0116 | [-0.0335, +0.0103] | 776 |
| words | all | 2034.4356 | 2001.9253 | -32.5103 | [-70.7354, +4.8970] | 776 |
| citations | all | 10.6276 | 10.674 | +0.0464 | [-0.2603, +0.3698] | 776 |
