# Evaluation: 4-agent crew vs single prompt

Generated 2026-12-20 22:57 · model `gemini/gemini-3.5-flash-lite` · judge `gemini/gemini-3.8-flash` · data: flipkart · 5 products × 4 deliverables

## Summary

| | Multi-agent crew | Single prompt |
|---|---|---|
| Blind judge wins (both orderings agree) | 16 | 0 |
| Judge score (1–10, avg of 4 criteria) | 8.41 | 7.37 |
| Automatic checks (0–1) | 0.85 | 0.79 |
| Avg tokens per product | 92,711 | 8,474 |

Ties (judges disagreed or called it even): 4.

## Judge scores by criterion

| Criterion | Crew | Single prompt |
|---|---|---|
| grounding | 8.25 | 7.67 |
| specificity | 8.38 | 7.03 |
| completeness | 8.43 | 7.5 |
| coherence | 8.6 | 7.28 |

## Per product

| Product | Deliverable | Winner | Crew auto | Single auto |
|---|---|---|---|---|
| boAt Rockerz 510 Super Extra Bass Blueto | Review insights report | crew | 0.81 | 0.86 |
| boAt Rockerz 510 Super Extra Bass Blueto | Pricing strategy report | crew | 0.81 | 0.86 |
| boAt Rockerz 510 Super Extra Bass Blueto | SEO product page | crew | 0.81 | 0.86 |
| boAt Rockerz 510 Super Extra Bass Blueto | Lead-generation marketing campaign | crew | 0.81 | 0.86 |
| Crompton 75 L Desert Air Cooler (White,  | Review insights report | tie | 0.9 | 0.72 |
| Crompton 75 L Desert Air Cooler (White,  | Pricing strategy report | crew | 0.9 | 0.72 |
| Crompton 75 L Desert Air Cooler (White,  | SEO product page | crew | 0.9 | 0.72 |
| Crompton 75 L Desert Air Cooler (White,  | Lead-generation marketing campaign | crew | 0.9 | 0.72 |
| Hindware Nevio Plus 60 Auto Clean Wall M | Review insights report | crew | 0.76 | 0.88 |
| Hindware Nevio Plus 60 Auto Clean Wall M | Pricing strategy report | tie | 0.76 | 0.88 |
| Hindware Nevio Plus 60 Auto Clean Wall M | SEO product page | crew | 0.76 | 0.88 |
| Hindware Nevio Plus 60 Auto Clean Wall M | Lead-generation marketing campaign | crew | 0.76 | 0.88 |
| Seagate One Touch with Password Protecti | Review insights report | tie | 0.92 | 0.69 |
| Seagate One Touch with Password Protecti | Pricing strategy report | crew | 0.92 | 0.69 |
| Seagate One Touch with Password Protecti | SEO product page | tie | 0.92 | 0.69 |
| Seagate One Touch with Password Protecti | Lead-generation marketing campaign | crew | 0.92 | 0.69 |
| Pigeon Favourite Electric Kettle (1.5 L, | Review insights report | crew | 0.87 | 0.82 |
| Pigeon Favourite Electric Kettle (1.5 L, | Pricing strategy report | crew | 0.87 | 0.82 |
| Pigeon Favourite Electric Kettle (1.5 L, | SEO product page | crew | 0.87 | 0.82 |
| Pigeon Favourite Electric Kettle (1.5 L, | Lead-generation marketing campaign | crew | 0.87 | 0.82 |

## Method

Both systems get the same tool data and the same model. The judge sees the two outputs as A and B, is given the ground-truth facts, and scores each deliverable twice with A/B swapped; a win counts only when both orderings agree. Automatic checks need no LLM: quote grounding (are quoted customer words really in the reviews?), price accuracy, SEO format limits, campaign completeness and whether real complaints are addressed.

**Limitations:** small sample; the judge is an LLM from the same family as the generator; results vary between runs.
