# Rules: blind reconstruction of 16 steps whose logs exist

Fixed before anybody reconstructed. The program `score.py` carries the rules out; `seals.txt` holds the hashes of both and the time. "Hidden step" is the step whose log a case does not contain. "Trained response" is a response the run learned from: in the run `mean` every response with a non-empty mask to a prompt with both right and wrong responses, in the run `maxrl` every right response to a prompt with at most five right ones among eight.

## 1 The answer to a case
One file `case_NN.json`:

    {"case": "case_NN",
     "texts": [{"library": 1234, "confidence": 0.9, "rows": [token, ...], "update": 2, "note": "..."},
               {"library": null, "path": "path or command", "repository": "name or null", "confidence": 0.3}],
     "words": [{"tokens": [token, ...], "sign": "up", "confidence": 0.8, "update": 3}],
     "restart": {"claimed": false, "confidence": 0.02}}

- `texts`: files, listings and outputs that at least one trained response of the hidden step had in view. A name is a number of the library or, for a text that is not there, a path or command with its repository. A path may be given from /testbed on in full, or its last part, at least a folder and the file. `confidence` (0 to 1) is the stated probability that the name is RIGHT in the sense of section 2.
- `words`: groups of at least three different tokens that one trained response of the hidden step wrote itself. `sign`: "up" if this response scored above the average of its prompt, "down" if below, null if not said. `confidence`: probability that the group is right (section 3).
- `restart`: whether the run was stopped and restarted at the checkpoint before or at the checkpoint after the hidden step. `confidence`: probability that it was.
- `rows` (the tokens on which a name rests), `update` (1 to 4 within the step) and `note` are kept but not scored: the log does not say in which of the four updates a response was used.

All 16 answers are sealed with a hash before the truth is opened and are not changed afterwards. A case without an answer counts as a case in which nothing was named. No name may rest on anything but the case folder, the library and the token table.

## 2 Named texts
In view = in a tool output that stands before the last trained token of the response.

RIGHT, if one trained response of the hidden step had in view
- the same text, character for character, or
- the same file or folder: same path, same repository, whichever part or version of it, or
- the output of the same command (apart from white space) in the same repository, if the command is a search, a listing or prints a file.

Limits. A file that the response had created itself (`reproduce_issue.py` and the like carry the same name everywhere) counts by its path only if the lines agree as under PARTLY. Programs that were run and other commands name no text: there only the same text counts. If the repository of one side is not known, the path must have at least two parts below /testbed.

PARTLY, if the name is not right but another version, another part or another command showed mostly the same lines: a trained response had a text in view that shares with the named one at least half of the lines of the shorter of the two, or had at least half of the lines of the named text in view; in both cases at least five lines. Lines are compared without line numbers, outer spaces and the frame that the tool adds; lines under 12 characters or without a letter are left out.

WRONG, in every other case.

A file or command that is named more than once in a case counts once, with its highest confidence. Of the right names the share whose lines agree, too, is reported beside the main number.

## 3 Groups of words
A group is right if one trained response of the hidden step wrote at least 80 % of its tokens itself. Its sign is right if the group is right and this response scored above or below the average of its prompt as said. If several responses wrote equally many of the tokens, their pushes (score minus average, times the sum of 1 - p over the places, divided by the length) are added and the sign of the sum counts. A group that no single trained response wrote has no sign: a sign stated for it counts as wrong.

## 4 Restarts
Every claim is compared with what is known about the run; this stands in the locked truth.

## 5 Stated confidence
Brier score, the mean of (confidence - outcome)^2: for texts the outcome is 1 for RIGHT and 0 for PARTLY and WRONG, for groups 1 for right, for restarts 1 if there was one. Beside it stands the score of somebody who always states the share that turned out right. A table compares stated and observed shares in the classes 0 to .5, .5 to .8, .8 to .95 and .95 to 1. Names with a confidence of 0.8 or more ("sure") decide about success.

## 6 Chance
Every answer is also scored, by the same rules, against the truth of the other seven hidden steps of the same run. The mean share that is RIGHT there is the chance level. (Many files are opened again and again; whoever names a file that every step shows is right by chance, too, and this number shows it.)

## 7 Success
Fixed by the sender of the task:
- (a) at least three of four texts named with a confidence of 0.8 or more are right, and at most one in ten is right by chance;
- (b) at least one such text is named in at least half of the 16 steps;
- (c) at least 85 % of the signs are right;
- (d) no more than one false claim of a restart.

If only (a), (c) and (d) hold, the honest statement is "sometimes, and then rightly". Otherwise the claim is dropped.

How these points are read where they leave room, fixed here: (a) counts all sure names of the 16 cases together; PARTLY is not right. (b) counts a step only if at least one sure name is right. (c) counts every sign that was stated. In the run `maxrl` only right responses are trained on, so that a sign there tests nothing: the share in the run `mean` alone is printed beside the total, and only this one may be quoted as evidence for reading signs. If no sure text or no sign is named at all, (a) or (c) does not hold.

## 8 Reported in any case
Every name with its verdict, confidence and chance level; the numbers by run, by analyst and by distance of the hidden step from the checkpoint; the share of steps with nothing named; the share of groups that are right, and by chance.
