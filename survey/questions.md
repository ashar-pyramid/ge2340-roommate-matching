# Survey questions and encoding

Form: https://docs.google.com/forms/d/e/1FAIpQLSf5iyoJzawxI1j8doE56BMuLipnQLq_dSV4_nOH66Knj9lWpQ/viewform

"Feature" means the answer is used in the pair score c_ij. "Check" means it is used only in data cleaning. "Info" means it is used only to describe the sample.

| # | Question | Answers | Encoding | Use |
|---|---|---|---|---|
| 0 | Do you agree to take part? | Yes, I agree / No | No ends the form | Consent |
| 1 | Gender | Male / Female / Prefer not to say | category | Hard constraint (same-gender pairs) |
| 2 | How long do you plan to live in the student residence? | One semester / One academic year / More than one academic year | s_i = 1/3, 2/3, 1 | Stay weight s_i |
| 3 | Year of study | Year 1–4 / Year 5 or above / Postgraduate | category | Info |
| 4 | Bedtime on weekdays | Before 11 PM / 11–12 / 12–1 / 1–2 / After 2 AM | 1–5 | Feature `bedtime` |
| 5 | Wake-up time on weekdays | Before 7 / 7–8 / 8–9 / 9–10 / After 10 AM | 1–5 | Feature `waketime` |
| 6 | How important is a spotless room? | 1 Not important – 5 Very important | 1–5 | Feature `tidiness` |
| 7 | How often do you clean? | 1 Rarely – 5 Every day | 1–5 | Feature `cleaning` |
| 8 | A messy or cluttered room does not bother me. | 1 Strongly disagree – 5 Strongly agree | 1–5 | Check (reverse of #6) |
| 9 | I prefer studying in absolute silence. | 1–5 agree scale | 1–5 | Feature `silence` |
| 10 | I frequently host study groups in my room. | 1–5 agree scale | 1–5 | Feature `study_groups` |
| 11 | Please select "Strongly Agree". | Strongly Disagree … Strongly Agree | pass if Strongly Agree | Check (attention) |
| 12 | How often will you have guests over? | 1 Never – 5 Very frequently | 1–5 | Feature `guests` |
| 13 | I am comfortable with evening noise. | 1–5 agree scale | 1–5 | Feature `noise_ok` |
| 14 | Room temperature | Cooler / Moderate / Warmer | 1–3 | Feature `temperature` |
| 15 | Describe yourself as a roommate (optional) | free text | sentence embedding | Text term t_ij (Approach C) |
| 16–20 | Rate Profiles A–E | 1 Very incompatible – 5 Very compatible | 1–5 | Evaluation (Spearman check) |

## Cleaning rules (fixed before looking at the data)

- Drop anyone who did not consent (the form already ends for them).
- Drop anyone who fails the attention check (#11 is not "Strongly Agree").
- Flag as inconsistent anyone with #6 ≥ 4 **and** #8 ≥ 4; drop them and report how many.
- Drop exact duplicate submissions.
- Keep "Prefer not to say" respondents for the rating check, but leave them out of pairing (the same-gender rule cannot be applied). Report how many.
- Remove names, IDs and contact details from free text before use.
