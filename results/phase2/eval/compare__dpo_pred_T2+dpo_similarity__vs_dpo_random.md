# test_mini: systems vs dpo_random

## dpo_pred_T2 (judged 776; ref judged 776)

| metric | subset | ref | system | diff | 95% CI | n |
|---|---|---|---|---|---|---|
| rubric | all | 0.7785 | 0.7823 | +0.0038 | [-0.0051, +0.0129] | 776 |
| rubric | explainer domains (no B&E) | 0.7784 | 0.7814 | +0.0031 | [-0.0064, +0.0123] | 726 |
| rubric | domain: Business & Economics | 0.78 | 0.7948 | +0.0148 | [-0.0260, +0.0576] | 50 |
| rubric | domain: Engineering | 0.7899 | 0.7929 | +0.0030 | [-0.0167, +0.0228] | 108 |
| rubric | domain: Health Sciences & Medicine | 0.7656 | 0.7681 | +0.0025 | [-0.0172, +0.0237] | 181 |
| rubric | domain: Humanities & Arts | 0.7272 | 0.7362 | +0.0090 | [-0.0152, +0.0340] | 111 |
| rubric | domain: Life & Earth Sciences | 0.7929 | 0.7951 | +0.0022 | [-0.0210, +0.0244] | 107 |
| rubric | domain: Physical & Theoretical Sciences | 0.8411 | 0.8382 | -0.0028 | [-0.0242, +0.0156] | 110 |
| rubric | domain: Social Sciences | 0.7628 | 0.7676 | +0.0048 | [-0.0246, +0.0331] | 109 |
| cite_support_rate | all | 0.6927 | 0.6959 | +0.0031 | [-0.0138, +0.0210] | 775 |
| cite_support_rate | explainer domains (no B&E) | 0.6965 | 0.6984 | +0.0019 | [-0.0158, +0.0193] | 725 |
| grounded_sentence_rate | all | 0.5403 | 0.535 | -0.0053 | [-0.0183, +0.0075] | 776 |
| grounded_sentence_rate | explainer domains (no B&E) | 0.5434 | 0.5373 | -0.0061 | [-0.0196, +0.0072] | 726 |
| tool_calls | all | 3.1997 | 3.2719 | +0.0722 | [+0.0232, +0.1199] | 776 |
| s2 | all | 2.6147 | 2.5966 | -0.0180 | [-0.0954, +0.0580] | 776 |
| serper | all | 0.5619 | 0.6585 | +0.0966 | [+0.0064, +0.1843] | 776 |
| browse | all | 0.0232 | 0.0168 | -0.0064 | [-0.0232, +0.0103] | 776 |
| words | all | 2028.0206 | 2001.9253 | -26.0954 | [-63.7708, +10.3232] | 776 |
| citations | all | 10.3698 | 10.674 | +0.3041 | [-0.0013, +0.6212] | 776 |

## dpo_similarity (judged 776; ref judged 776)

| metric | subset | ref | system | diff | 95% CI | n |
|---|---|---|---|---|---|---|
| rubric | all | 0.7785 | 0.7774 | -0.0010 | [-0.0096, +0.0073] | 776 |
| rubric | explainer domains (no B&E) | 0.7784 | 0.7772 | -0.0012 | [-0.0099, +0.0077] | 726 |
| rubric | domain: Business & Economics | 0.78 | 0.7807 | +0.0007 | [-0.0310, +0.0306] | 50 |
| rubric | domain: Engineering | 0.7899 | 0.7826 | -0.0073 | [-0.0264, +0.0115] | 108 |
| rubric | domain: Health Sciences & Medicine | 0.7656 | 0.7659 | +0.0003 | [-0.0192, +0.0213] | 181 |
| rubric | domain: Humanities & Arts | 0.7272 | 0.7277 | +0.0005 | [-0.0220, +0.0229] | 111 |
| rubric | domain: Life & Earth Sciences | 0.7929 | 0.8086 | +0.0157 | [-0.0020, +0.0328] | 107 |
| rubric | domain: Physical & Theoretical Sciences | 0.8411 | 0.8275 | -0.0136 | [-0.0336, +0.0064] | 110 |
| rubric | domain: Social Sciences | 0.7628 | 0.7596 | -0.0032 | [-0.0308, +0.0243] | 109 |
| cite_support_rate | all | 0.6927 | 0.6966 | +0.0039 | [-0.0130, +0.0219] | 774 |
| cite_support_rate | explainer domains (no B&E) | 0.6964 | 0.7019 | +0.0055 | [-0.0118, +0.0226] | 724 |
| grounded_sentence_rate | all | 0.5403 | 0.5426 | +0.0023 | [-0.0109, +0.0151] | 776 |
| grounded_sentence_rate | explainer domains (no B&E) | 0.5434 | 0.5471 | +0.0038 | [-0.0096, +0.0179] | 726 |
| tool_calls | all | 3.1997 | 3.25 | +0.0503 | [+0.0039, +0.0980] | 776 |
| s2 | all | 2.6147 | 2.5593 | -0.0554 | [-0.1392, +0.0309] | 776 |
| serper | all | 0.5619 | 0.6624 | +0.1005 | [+0.0116, +0.1920] | 776 |
| browse | all | 0.0232 | 0.0284 | +0.0052 | [-0.0180, +0.0284] | 776 |
| words | all | 2028.0206 | 2034.4356 | +6.4149 | [-29.9232, +43.2030] | 776 |
| citations | all | 10.3698 | 10.6276 | +0.2577 | [-0.0528, +0.5670] | 776 |
