# test_mini: systems vs dr_tulu_released

## dpo_pred_T2 (judged 776; ref judged 776)

| metric | subset | ref | system | diff | 95% CI | n |
|---|---|---|---|---|---|---|
| rubric | all | 0.7743 | 0.7823 | +0.0080 | [-0.0012, +0.0168] | 776 |
| rubric | explainer domains (no B&E) | 0.7729 | 0.7814 | +0.0086 | [-0.0009, +0.0178] | 726 |
| rubric | domain: Business & Economics | 0.7956 | 0.7948 | -0.0008 | [-0.0321, +0.0290] | 50 |
| rubric | domain: Engineering | 0.7881 | 0.7929 | +0.0049 | [-0.0158, +0.0253] | 108 |
| rubric | domain: Health Sciences & Medicine | 0.7706 | 0.7681 | -0.0025 | [-0.0214, +0.0165] | 181 |
| rubric | domain: Humanities & Arts | 0.7101 | 0.7362 | +0.0261 | [+0.0044, +0.0487] | 111 |
| rubric | domain: Life & Earth Sciences | 0.7795 | 0.7951 | +0.0156 | [-0.0067, +0.0399] | 107 |
| rubric | domain: Physical & Theoretical Sciences | 0.8297 | 0.8382 | +0.0085 | [-0.0124, +0.0279] | 110 |
| rubric | domain: Social Sciences | 0.7617 | 0.7676 | +0.0059 | [-0.0273, +0.0395] | 109 |
| cite_support_rate | all | 0.6983 | 0.696 | -0.0023 | [-0.0187, +0.0143] | 774 |
| cite_support_rate | explainer domains (no B&E) | 0.7041 | 0.6985 | -0.0056 | [-0.0221, +0.0113] | 724 |
| grounded_sentence_rate | all | 0.5386 | 0.535 | -0.0036 | [-0.0165, +0.0092] | 776 |
| grounded_sentence_rate | explainer domains (no B&E) | 0.5447 | 0.5373 | -0.0075 | [-0.0206, +0.0056] | 726 |
| tool_calls | all | 3.2023 | 3.2719 | +0.0696 | [+0.0206, +0.1186] | 776 |
| s2 | all | 2.616 | 2.5966 | -0.0193 | [-0.1005, +0.0593] | 776 |
| serper | all | 0.5644 | 0.6585 | +0.0941 | [+0.0026, +0.1843] | 776 |
| browse | all | 0.0219 | 0.0168 | -0.0052 | [-0.0219, +0.0116] | 776 |
| words | all | 2026.9704 | 2001.9253 | -25.0451 | [-64.6152, +12.3361] | 776 |
| citations | all | 10.3724 | 10.674 | +0.3015 | [-0.0309, +0.6237] | 776 |
