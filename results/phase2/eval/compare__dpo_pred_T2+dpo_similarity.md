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

## dpo_similarity (judged 776; ref judged 776)

| metric | subset | ref | system | diff | 95% CI | n |
|---|---|---|---|---|---|---|
| rubric | all | 0.7743 | 0.7774 | +0.0031 | [-0.0056, +0.0117] | 776 |
| rubric | explainer domains (no B&E) | 0.7729 | 0.7772 | +0.0043 | [-0.0049, +0.0138] | 726 |
| rubric | domain: Business & Economics | 0.7956 | 0.7807 | -0.0149 | [-0.0375, +0.0082] | 50 |
| rubric | domain: Engineering | 0.7881 | 0.7826 | -0.0054 | [-0.0251, +0.0140] | 108 |
| rubric | domain: Health Sciences & Medicine | 0.7706 | 0.7659 | -0.0047 | [-0.0223, +0.0129] | 181 |
| rubric | domain: Humanities & Arts | 0.7101 | 0.7277 | +0.0176 | [-0.0032, +0.0392] | 111 |
| rubric | domain: Life & Earth Sciences | 0.7795 | 0.8086 | +0.0290 | [+0.0078, +0.0519] | 107 |
| rubric | domain: Physical & Theoretical Sciences | 0.8297 | 0.8275 | -0.0023 | [-0.0206, +0.0143] | 110 |
| rubric | domain: Social Sciences | 0.7617 | 0.7596 | -0.0021 | [-0.0362, +0.0329] | 109 |
| tool_calls | all | 3.2023 | 3.25 | +0.0477 | [-0.0026, +0.0966] | 776 |
| s2 | all | 2.616 | 2.5593 | -0.0567 | [-0.1418, +0.0296] | 776 |
| serper | all | 0.5644 | 0.6624 | +0.0979 | [+0.0039, +0.1920] | 776 |
| browse | all | 0.0219 | 0.0284 | +0.0064 | [-0.0129, +0.0284] | 776 |
| words | all | 2026.9704 | 2034.4356 | +7.4652 | [-30.0413, +45.3133] | 776 |
| citations | all | 10.3724 | 10.6276 | +0.2552 | [-0.0696, +0.5735] | 776 |
