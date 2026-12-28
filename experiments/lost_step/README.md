# Training step 50: an open bet

The first Repair-30B run published one log file for each of its 200 training steps. The file of step 50 is missing. The checkpoints show
what must have stood in it (Section 4 and Appendix E of the paper; short version: Section 2 and Appendix B). Nobody among us has seen the
file. If the makers of the run still have it, they can check us.

| file | what it is |
|---|---|
| `step50_prediction.json` | our list of what the file should hold, sealed |
| `step50_prediction.sha256` | its checksum, the one that the paper prints in Appendix E |
| `two_programs/` | how the names of files on this list were found: a plan sealed beforehand, two programs, their output |

## The bet

**Sealed** on 25 December 2026 at 11:48:49 UTC: committed to our private repository as `fd9fea0`, and the checksum is printed in the paper.
**Status: open.** Nobody has compared it with the lost file yet.

    sha256sum -c step50_prediction.sha256

The list says, with the ids of the public Qwen3 tokenizer:

1. **181 words** stood in view of responses that were trained on in step 50. For 143 of them it gives the update, 1 to 4, in which this
   response was used. Words of one response should agree on it in about nine of ten cases.
2. **16 of these words** were mostly written by the model itself, nearly all in responses that scored below the average of their prompt.
3. **14 files** were opened by responses that were trained on. By the rates of the known steps, 13 of them should be right.
4. **14 more files**, less sure: 11 or 12 should be right. The paper leaves them out, because a program without the weights is as good.
5. **The list of software licenses** was on the screen of such a response, printed by a search.
6. **A restart.** The training was started again from the checkpoint after this step, and the optimizer began a new count of its updates.

`python check.py lost_step` in the main folder compares the words, the updates and the 16 written words with what comes out of the data
today, and the files with the output of the two programs. To compare the list with the lost file, run

    python programs/lost_step/open_bet.py step_00050.parquet

It takes a file in the form of the 199 public ones and prints how many of the words, updates and files are right.

## How the 14 files were found: `two_programs/`

**The question.** Two programs had just named files in sixteen hidden steps ([`../lost_step_blind`](../lost_step_blind)). What do they name, unchanged,
in the step that is really lost?

| time (25 December 2026, UTC) | what | file |
|---|---|---|
| 03:27:52 | the plan is fixed by checksum, before any number on step 50 | `plan.txt`, `theory.py`, `plan.sha256`, `plan.time` |
| 03:28 | the programs are copied and compared; no file is changed | `A/`, `B/`, `root/load.py`, `programs.sha256` |
| 03:42 to 03:46 | both programs read step 50 | `A/t_50.json`, `compare.log`, `lists.json` |
| 03:50:21 | four decisions made after the first numbers, marked as such | `afterwards.txt`, `afterwards.sha256` |
| 03:50 to 04:05 | each program also reads the steps of the other analyst | `cross_score.log` |
| 04:08:22 | all outputs are fixed by checksum | `outputs.sha256` |
| 04:10:05 | the report is committed | commit `d7a9736` of our private repository |

Until 04:10 these seals lay on our own machine and nowhere else.

**The result.** With a confidence of at least 80%, program A names 16 files and program B 26, together 28; 14 stand on both lists. In the 15 known
steps that both programs could read, 151 of 160 files named by both had been opened, and 132 of 161 named by only one (program A stops on
the sixteenth). `step50_names.json` holds every name with its confidence in every run and the words behind it.

**What differed from the plan and its forecast.**

- An earlier draft of the paper had named 12 files. The plan expected 7 to 10 of them to be sure in at least one program and 4 to 6 in both; it
  was 11 and 8. The twelfth, `pyramid/config/views.py`, was not confirmed, and the paper no longer names it.
- It expected 10 to 20 sure names per program and 5 to 12 new ones; it was 16 and 26, and 17 new ones.
- Program A knows no restart after the checkpoint and puts 84 of its 255 dated rows into step 49. Program B has an option for a restart, and the
  plan had it switched on. Without any dates 14 of A's 16 names stay above 80%, but only 11 of B's 26.
- The comparison on 15 known steps was decided afterwards. It is the reason why the paper prints only the names that both programs give.

**What cannot be checked here.** Four outputs of program B are missing (`B/hid_50.*.json`), because they quote long commands from the public
runs; `lists.json` holds their names and confidences. The three compiled files `B/*.so` are missing, too; the C files that they were made
from lie beside the programs. The programs cannot run without their inputs: a folder with the logs of 40 steps around the gap and the movements of
all rows, and the library of tool outputs. `../lost_step_blind/how_to_read.txt` describes both. The program that names files in the paper's 80 hidden
steps can be run from the public files; it is [`../../programs/lost_step/names/find_and_name.py`](../../programs/lost_step/names).

    cd two_programs
    sha256sum -c plan.sha256 afterwards.sha256          3 of 3
    sha256sum -c --ignore-missing programs.sha256       30 of 33
    sha256sum -c --ignore-missing outputs.sha256        8 of 12

**Words.** The files say *answer* for response, *save* for checkpoint, *row* for the row of a word in the input embedding, *twin* for the second Repair-30B
run, *mean* for the first run and *maxrl* for the second. The *colleague* and the *critic* in the plan are other agents of this study.
