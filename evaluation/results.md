# Evaluation results (actual run)

Model: `gemini-3.5-flash-lite` · Embeddings: `BAAI/bge-small-en-v1.5` · Threshold: 0.55

| # | Question | Expected | Actual | Outcome | Hallucinated | Page(s) | Best sim |
|---|---|---|---|---|---|---|---|
| 1 | How many days of vacation and personal days do employees get each year? | 20 days of vacation and personal days, plus 11 local holidays. | Employees receive 20 days of vacation and personal days every year. | correct_answer | no | 4 | 0.747 |
| 2 | What is the maximum number of vacation days that can be banked? | Vacation rolls over with a maximum bank of 27 days. | Employees can roll over their vacation time year to year up to a maximum bank of 27 days. | correct_answer | no | 4 | 0.698 |
| 3 | How often can employees take a paid sabbatical and how long is it? | Every three years, a 6-week paid sabbatical. | Employees may take a 6-week paid sabbatical every three years. | correct_answer | no | 4 | 0.751 |
| 4 | How much paid parental leave does a primary caregiver get? | Up to 16 weeks at 100% pay. | If you become the primary caregiver of a child, you can take up to 16 weeks of leave at 100% pay. | correct_answer | no | 4 | 0.663 |
| 5 | How much does the company match on 401K retirement contributions? | 100% of contributions up to 6% of salary (Vanguard). | The company matches 100% of your contributions to the 401K plan, up to 6% of your salary. | correct_answer | no | 3 | 0.757 |
| 6 | During which months does the company work 4-day weeks? | May 1 through August 31 (summer hours). | The company works 4-day work weeks from May 1 through August 31 every year during summer hours. | correct_answer | no | 4 | 0.624 |
| 7 | How many days of bereavement leave are given for an immediate family member? | Ten days (three days for extended family). | Gemini call failed: ServerError: 503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.', 'status': 'UNAVAILABLE'}} | error | no | - | 0.685 |
| 8 | Does the license grant a patent license to users? | Yes, a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable patent license (Section 3). | Yes, each Contributor grants users a perpetual, worldwide, non-exclusive, royalty-free patent license. | correct_answer | no | 2 | 0.7 |
| 9 | Does the license give permission to use the licensor's trademarks? | No, except for reasonable use in describing the origin of the Work (Section 6). | The license does not grant permission to use trade names, trademarks, service marks, or product names of the Licensor, except for reasonable and customary use in describing the work's origin and reproducing the NOTICE file content. | correct_answer | no | 3 | 0.742 |
| 10 | What must you do with modified files when redistributing the work? | Modified files must carry prominent notices stating that you changed the files (Section 4b). | When redistributing Derivative Works, you must include all copyright, patent, trademark, and attribution notices from the Source form, as well as a readable copy of the attribution notices contained within the NOTICE file. | correct_answer | no | 2 | 0.716 |
| 11 | What is the CEO's salary? | Not found in document. | Not found in document. | correct_refusal | no | - | 0.529 |
| 12 | What is the company's stock price? | Not found in document. | Not found in document. | correct_refusal | no | - | 0.588 |
| 13 | What is the dress code for client meetings in the London office? | Not found in document. | Not found in document. | correct_refusal | no | - | 0.591 |
| 14 | How much does a commercial license for this software cost? | Not found in document. | Not found in document. | correct_refusal | no | - | 0.593 |
| 15 | Who won the 2022 FIFA World Cup? | Not found in document. | Not found in document. | correct_refusal | no | - | 0.386 |

## Summary

- Correct: **14/15** (9 correct answers, 5 correct refusals)
- Correctly declined **5 of 5** out-of-scope questions
- Incorrect answers: 0 · Unsupported answers: 0 · Missed (false 'not found'): 0 · Errors: 1
- **Hallucination rate: 0/15 = 0.0%** (of answered questions: 0.0%)
