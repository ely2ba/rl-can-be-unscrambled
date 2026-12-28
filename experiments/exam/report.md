# The frozen package for the final exam: what it is, what it repeats, what it can and cannot decide

Plan sealed 25 Dec 2026, 02:19:48 UTC (`plan.txt`, sha256 ce277b3f...). Everything decided later is marked **afterwards**. The exam run stayed closed, except for one look at field names (section 6).
The machine was restarted at 04:31; a second worker went on from 04:33 with the same plan and decisions, repaired the points of section 5, no. 7, and ran every rehearsal again with the final programs.

## 1 Bad news first

1. **The exam will probably say nothing about the two corrections.** They matter only if the uncorrected tests ring. With the poorer data of the exam run they hardly do: Repair-32B, treated as if it had the exam's data, accuses 21 of 3,058 true logs
   without the course over time (463 with its true probabilities), and real groups ring in at most 1.8 % of the audits without the gain by length (90.5 %). I give "confirmed" .15 to each.
2. **One of the five tests cannot be done at all.** "Who was trained on" is read from the input embedding. The adapters of the exam run hold no matrix for it. The verdict is "cannot tell" by construction, for the substitute, too.
3. **The exam log has no sampling probabilities, and that costs power.** The package guesses them from the texts. The guess goes along with the truth by r = .61 and .63 inside the rows (plain counts .41 and .39; raw steps 25 and 100 of Repair-30B).
   With a dose of that quality the old runs give: reading 87.7 % instead of 95.6 % (Repair-30B) and 80.1 % instead of 95.7 % (Repair-32B); half a reward in 3 % of the prompts is found in 95 and 25 % of the audits instead of 100 and 99 %.
4. **On the nearest relative the main test cannot tell.** Practice run (grpo2: same base model, same service, 40 steps, 10,240 short responses): 96 of 200 false logs exposed; the reader's own error bars promise 49 %.
5. **I set aside a rule of my own plan.** The plan would have chosen plain counts; I took the guess, and later improved it (section 5, first point). No reward, no weight and nothing of the exam run entered that choice.
6. **Single readings that are far off blind the audit in small groups.** On Repair-32B with the poorer dose and unequal saves one error is 36 times the usual size; the alarm line for groups of 270 responses rises from 6 to 12,
   and not even a whole reward is found. The groups of the exam run should be about four times as large, which helps.
   Cutting errors at four times their usual size would repair it (tried **afterwards**: line 6). It is not in the package, because the exam shall test the paper's version.
7. Not repeated from the weights: "59,663 of 59,672" for Repair-32B. The tables of that input embedding are no longer on this disk; only the stored decisions were scored again (same number).

## 2 The package

- One command: `bash exam.sh`. It checks the seal and the machine, fetches, checks the log against its card, runs the tests, prints the fallbacks used and the verdicts by `rules.md`. Stopped? The same command goes on where it was.
  `bash exam.sh check` only checks the seal and the machine. What has to be there in another container: section 8.
- Results: `<EXAM_WORK>/exam/results/` (`verdict.json`) and everything printed in `<EXAM_WORK>/exam.log`; EXAM_WORK is `plan73/exam_work` if nothing else is said.
- Requests: 453 (430 step files, 11 heads and 11 matrices of adapters by byte range, the public tokenizer), 1.3 GB in all, one at a time with pauses. Raw files stay in memory.
  On the disk at most about 510 MB (as in the made-up run below), more likely 300 to 350 (a real step of Repair-30B makes .25 MB); the program stops itself at 540 MB.
- Measured on a made-up run of full size (60 steps, 768 responses of 3,400 tokens): peak memory 1.4 GB (fetch, longest step), 1.4 (reading), .9 (audit), 1.5 (two logs); two programs side by side if 5 GB are free, else one after the other.
- Expected time: about 2 hours for fetching and the tables (15 s a step in the made-up run), 2 to 3 for the tests, if two processors are free; up to twice that on a machine as busy as this one was.
- Programs: `ready.py` (is all there?), `get.py` `hub.py` `texts.py` (fetch, tables), `check.py`, `steps.py` `world.py` (the model of a change),
  `twosums.py` `twologs.py` (c), `single.py` (a), `tokens.py` `audit.py` (d, e), `trained.py` (b), `verdict.py`, `exam.py`.
  Constants and files: `runs.py` `pick.py`. Rehearsal only: `old.py`, `rehearsal/`.
- Fallbacks, limits, and what is reported if the run is not what its card says: `rules.md`, sections 3 to 6. Forecast: `forecast.md`.

## 3 Rehearsal: the paper's numbers again

All from the stored tables, by the same programs that will read the exam run (`rehearsal/results.txt`, `verdicts.txt`). One state of the programs gave all numbers (`final_runs.log`); against the states before the restart no count changed.

| test | run | paper | package |
|---|---|---|---|
| (c) all / half / quarter; X, H | Repair-30B run 1 | 200 199 168; 21, 6 of 2,897 | the same |
| | Repair-30B run 2 | 194 106 27; 14, 3 of 3,331 | the same |
| | Repair-32B | 197 182 109; 7, 57 of 3,058 | the same |
| without the course | Repair-30B run 1 | 200 198 165; 24, 9 | the same |
| | Repair-30B run 2 | 190 95 20; 17, 9 | 190 95 21; 17, 9 |
| | Repair-32B | 196 159 77; 463, 531 | 196 159 77; 463, 532 |
| (d) without / with gain by length, % | Repair-32B, stored readings | 12.8 26.5 59.8 / 3.0 2.2 1.5 | the same |
| | Repair-30B, stored readings | .5 2.5 2.2 / .5 1.8 1.0 | the same |
| | Repair-32B, own readings | | 22.2 44.5 90.5 / 2.8 1.0 3.5 |
| | Repair-30B, own readings | | 3.8 4.0 3.5 / 2.8 3.2 3.2 |
| (e) half a reward found | Repair-32B / Repair-30B | .84 .96 1.00 / .91 .97 1.00 | the same; own readings .86 .95 .99 / .94 .99 1.00 |
| (a) pairs right | Repair-32B, from step 20 | 97.3 % of 22,739 (untreated 96.6) | the same; own reader 96.3 % |
| | Repair-30B run 1 | 93.6 % of 42,008 (no reward used) | own reader 95.6 % of 42,189; foreign weights 50.1 % |
| (b) trained / untrained that moved | Repair-30B run 1 | 7,872 of 8,368 / 8 of 10,607 | the same |
| | Repair-30B run 2 | 2,042 of 2,042 / 0 of 19,152 | the same |

The verdict program gives what the paper says: Repair-32B passes and confirms both corrections; Repair-30B run 1 passes and tests neither.

## 4 The same without what the exam run lacks

A dose as good as the guess was made from the true one (`/m`: r = .63 inside the rows, as measured for the guess), because the order of the tokens, which the guess needs, is stored for no whole old run except Sales-27B.

| old run with that dose | (a) | (c) with the course; X, H | (c) without | (d) without / with gain by length, % | (e) half a reward found |
|---|---|---|---|---|---|
| Repair-30B run 1 | 87.7 % | 198 168 86; 6, 9 of 2,897 | 198 167 83; 8, 9 | 1.2 .8 .8 / .8 1.0 .8 | .39 .71 .95 |
| the same, saves 10 to 40 steps apart | 82.4 % | | | 6.2 5.5 1.8 / 6.5 6.0 2.0 | .06 .35 .84 |
| Repair-30B run 2 | | 136 22 5; 20, 15 of 3,331 | 131 17 5; 21, 15 | | |
| Repair-32B | 80.1 % | 186 133 55; 4, 15 of 3,058 | 180 115 37; 21, 34 | .8 1.0 1.8 / .8 1.2 1.2 | .00 .02 .25 |
| the same, saves 10 to 40 steps apart | 78.2 % | | | .5 1.2 1.5 / .0 1.2 1.2 | .00 .00 .01 |
| plain counts: Repair-30B run 1 / Repair-32B | | 186 107 25; 2, 2 / 148 69 22; 6, 1 | | | |

- By the rules: (a) passed four times; (c) passed, cannot tell (run 2), passed; (d) passed three times, once cannot tell; (e) twice passed, once failed, once cannot tell; both corrections "not tested", once "cannot tell".
- Sales-27B (adapter, 2,560 responses between the saves; here the package's own guess): 96.8 / 97.8 % with the guess, 97.1 / 98.4 with the true probabilities, 96.4 / 96.2 with plain counts (runs s0 / s2).
- Learning rate cut to a quarter in the middle, built into Repair-30B run 1 (`r30-1fall`): the learned course falls to .36 of its value (the uncut run rises to 1.38, so .35 was to be expected).
- Practice run through the whole command, from the download to the verdict: 6 requests, 2.5 minutes. Reading 74.8 % of 6,329 pairs (foreign weights 60.9 %: the change of steps 21 to 40 also tells which style was rewarded before);
  (c) 96 / 30 / 7, X 4 and H 4 of 697; audits quiet and blind; verdicts: (a) passed, everything else cannot tell.

## 5 Decided afterwards

1. The dose. Plan: the guess if it beats plain counts by .02 on Sales-27B and the practice run; it did by .005 only. Those texts are written freely (mean 1 - p about .55). The exam texts are not (its card prints .44 to .50 nats a token),
   and on Repair-30B, whose texts are alike in that, the first version of the guess won by .026 and .028 (two stretches of raw steps). So the guess was taken.
   Then longer contexts and the square were chosen on two raw steps by the correlation with the true 1 - p (`look/choose_dose*`): information 3.7 and 3.1 times that of plain counts, against 2.3 and 1.9 for the planned contexts of 1 to 4 tokens.
2. Audit: scale, gain by length and noise are taken for every stretch by itself, and stretches count by their precision. On a made-up run with unequal stretches one common gain rang in 19 % of the audits.
   With one stretch this is the paper's audit, digit by digit.
   Stretches whose reading hardly goes along with the log (r below .1) are left out; at most 700 tokens; labels with fewer than ten prompts are pooled.
3. The limit for real groups went from 4 to 5 %, because two healthy old runs reach 3.2 and 3.5 %; "failed" now needs an interval that lies above 5 %, as for the true logs of test (c); between: cannot tell.
4. At most 3,500 words in test (c) and doses as one byte: memory and disk. Success of the exam run: reward above 0, as its card says, instead of the middle between two quantiles.
5. Pay beyond success and failure (bonus for the format) gets a column of its own beside the kinds; a struck-out success becomes an ordinary failure.
6. Missing files, odd rows, repeated question numbers, a program that breaks off, a stretch that cannot be read: rules added while testing the reader (`rules.md`, 1 to 3).
7. After the restart, no number of a test was changed. A transfer that is cut off is tried again (before, three of them would have handed the exam to the substitute), and a refusal counts after the third.
   `ready.py` first looks for packages, processor, memory and disk. Two starts at a time are refused. The fallbacks used are printed. "Log and weights do not fit" got its two limits (`rules.md`, 6).

## 6 What was touched of the exam run

- One request, 02:20:11 UTC: the first 64 kB of one transcript file (step 176). Printed were names of fields, their types and yes/no answers about the format (`look/schema_look.log`). No value was printed or kept; the bytes were thrown away.
- File names and revisions come from the lists that the choice of the run had stored; all 441 files are in those lists. The cards, with their success rates and text lengths by step, I read as stored. The substitute was not opened.
- Other requests: tokenizer and file list of the base model (2), practice run (18), raw step files of Repair-30B (43), download test (17). Every "429" was waited out as asked.

## 7 Tests of the parts, wrong guesses, limits

- Download: byte ranges of the output matrix of two old checkpoints (Repair-30B, steps 100 and 110; 8,192 rows): change, size and share of moved numbers equal the stored ones exactly (`rehearsal/download_test.json`).
- Reader: made-up rows with the exam's columns (`rehearsal/test_reader.py`). Whole package: a made-up run with the exam's columns, sizes and saves (`rehearsal/fake.py`);
  it proves nothing about the method, because its weights come from the package's own equations.
- Downloader against a badly behaving server of our own (`test_hub.py`), a made-up run full of holes (`test_holes.py`), `verdict.py` on both sides of every limit of `rules.md` (`test_verdict.py`, 66 cases): all right.
- The whole command ran twice, with downloads, on a copy with the practice run in the place of the exam run: the same results byte by byte.
  A changed, a strange and a missing file and a second start were refused; the main program was killed in the middle, and the same command went on.
  Not tested: the real downloads of the exam run (forbidden) and steps of more than 7 million tokens (its cap of 8,000 tokens a response makes them unlikely).
- Guesses of the plan that were wrong: "the guess beats plain counts by .05 to .10 on Sales" (.004 to .016); "Sales .85" (.97); "grpo2 .65" (.75); plain counts "about 180 of 200 on Repair-32B, at least 195 on run 1" (148 and 186).
- One run, one owner, adapters only. The rehearsal cannot show how much the reading direction turns over 430 steps and eight environments; this is the largest risk for (a) and (c).
- The intervals of (c) count words as if they were independent; they share responses. The hidden rewards of (d) and (e) are calculated, not trained.

## 8 What has to be there in another container

- The folder `exam/` as it is, at any place (tar or git; `_sums.so` must come along). The script refuses changed, missing and additional files. The rest of the project is not needed; only the rehearsal programs (`old.py`, `rehearsal/`) read it.
- Linux on x86-64 with AVX2, FMA and BMI2 (rehearsed on an Intel Xeon with AVX-512); bash, coreutils, findutils, grep, sed; no compiler. 2.5 GB of free memory (from 5 GB on two programs run side by side), 650 MB of disk.
- Python 3.11 or newer (rehearsed with 3.11.18): `pip install numpy==2.2.6 tokenizers==0.22.2`, `pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`. Other versions run, too; they are printed and must be reported.
- https to huggingface.co and to the file server it points to (us.aws.cdn.hf.co on 25 December); no account, no key. HTTPS_PROXY and SSL_CERT_FILE are heeded.
- `EXAM_PYTHON` = path of that Python; `EXAM_WORK` = a folder outside of the package for downloads and results. Example: `EXAM_PYTHON=/usr/bin/python3 EXAM_WORK=/data/exam_work bash exam.sh check`, then the same without `check`.
- It takes hours: `nohup bash exam.sh > /dev/null 2>&1 &` and look into `exam.log`. A second start while one is running is refused.
- Processor without AVX2: compile `sums.c` as its first lines say (without `-march`), outside of the package, and name the file in `EXAM_SUMS`. The seal holds; say so in the result.
- Tried: a mount space without the scratch folder, package and Python at other paths, only PATH, HOME, proxy and certificate variables set. One line added to that copy put the practice run in the exam's place: 6 requests, 2.5 minutes.
