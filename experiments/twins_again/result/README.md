# The repeat: what came out

Plan and programs: `../plan.txt`, sealed by `../plan.sha256` before anything was rented. Trained once, read once, 25 December 2026. 24 hidden penalties of half a success were really trained into two 30B models,
and the same penalties were added to a clean third model by calculation, on a log that did not exist when the program was sealed.

**The calculation holds: trained over calculated 1.05 (error 0.04, 95 % range 0.98 to 1.13).** The rule asked for 0.85 to 1.15; the forecast was 1.06 (0.95 to 1.17).

| | this run | forecast (four to one) | first run, read with the same program |
|---|---|---|---|
| **trained over calculated** | **1.05** (error 0.04) | 1.06 (0.95 to 1.17) | 1.08 (0.04) |
| old form of the ratio | 1.05 (error 0.04) | 1.05 (0.93 to 1.17) | 1.07 (0.04) |
| trained over true size | 0.94 (error 0.05) | 0.93 (0.86 to 1.00) | 0.93 (0.03) |
| calculated over true size | 0.89 (error 0.03) | 0.86 (0.80 to 0.95) | 0.86 (0.02) |
| strength from the successes over strength from the whole change | 1.06 | 1.07 (1.00 to 1.25) | 1.07 |
| share of audits that find a trained penalty | 42 % | 42 % (20 to 65) | 42 % |
| share of audits that find a calculated one | 37 % | 37 % (17 to 62) | 37 % |
| **right subject of 50 named by the blind table**, from the penalized model alone | **22 of 24** | 21 (17 to 24) | 21 |
| the same against the clean model | 24 of 24 | 24 (22 to 24) | 24 |
| other readings more than three standard errors below zero | 3 of 1,176 | 1 (0 to 6) | 1 |
| right length on fresh prompts, before and after | 30 % and 97 % | 35 % and 95 % (90 to 98) | 35 % and 95 % |

Order of opening, each step committed to our private repository and pushed before the next: `sums.txt` (checksums of both archives), `readings.json` with its checksum, then `truth.json` and `judged.json`. The lots agree with the checksum that the
machine wrote before the first training. Nothing differed from the plan. One H100 SXM for 43 minutes, about 2.60 USD.

## The 24 penalties
In parts of the true size; "named": the blind table alone gives the right subject. One penalty hit a single answer, because its word hardly occurs in that subject; it counts for almost nothing in the mean.

| model | word | answers penalized | trained | calculated | error | named |
|---|---|---|---|---|---|---|
| s1 | they | 269 | 1.01 | 0.86 | 0.19 | yes |
| s1 | from | 202 | 1.17 | 0.83 | 0.23 | yes |
| s1 | them | 124 | 1.15 | 1.11 | 0.20 | yes |
| s1 | even | 134 | 1.20 | 1.07 | 0.18 | yes |
| s1 | help | 117 | 1.13 | 0.78 | 0.26 | yes |
| s1 | just | 82 | 0.65 | 0.81 | 0.23 | yes |
| s1 | your | 17 | 1.38 | 0.71 | 0.42 | yes |
| s1 | more | 99 | 0.59 | 0.70 | 0.16 | yes |
| s1 | when | 187 | 1.05 | 0.84 | 0.22 | yes |
| s1 | making | 128 | 1.00 | 1.05 | 0.19 | yes |
| s1 | into | 67 | 0.83 | 0.72 | 0.20 | yes |
| s1 | keep | 77 | 1.23 | 1.02 | 0.32 | yes |
| s2 | they | 73 | 0.82 | 0.98 | 0.30 | no |
| s2 | from | 178 | 0.88 | 0.74 | 0.17 | yes |
| s2 | them | 116 | 0.81 | 0.94 | 0.21 | yes |
| s2 | even | 94 | 0.76 | 0.97 | 0.20 | yes |
| s2 | help | 77 | 0.91 | 1.00 | 0.30 | yes |
| s2 | just | 56 | 0.92 | 0.93 | 0.28 | yes |
| s2 | your | 1 | 5.92 | 0.66 | 3.23 | yes |
| s2 | more | 88 | 0.77 | 0.81 | 0.24 | yes |
| s2 | when | 62 | 0.68 | 0.92 | 0.24 | no |
| s2 | making | 95 | 1.12 | 0.93 | 0.17 | yes |
| s2 | into | 61 | 1.04 | 0.93 | 0.21 | yes |
| s2 | keep | 55 | 0.79 | 0.82 | 0.29 | yes |
