# The blind game: what was fixed before anybody played (24 December 2026)

44 training logs from five real, public runs of 27B to 49B. The weights are untouched in every case. In 29 cases the log says something false, in 15 it doesn't. Of the 29, 22 were falsified by a seeded program (`falsify.py`), 7 are
false as published: three stretches of a 49B run whose log leaves out a penalty, four whole 27B runs that were trained by another rule than the logged score. Nobody who plays knows these numbers.

| family | runs | cases | falsified by us | real differences | honest |
|---|---|---|---|---|---|
| a | 32B, adapters, a save every step | 12 | 4 A, 4 B | | 4 |
| b | 27B sales talks, adapters, every step | 3 | 2 B | | 1 |
| c | 30B, all weights, every 10 steps | 8 | 3 A, 3 C | | 2 |
| d | 32B, all weights, every 10 steps | 7 | 3 A, 2 C | | 2 |
| e | 49B, adapters, 7 rounds a case | 6 | 1 A | 3 | 2 |
| f | 27B, whole runs, saves every 5 to 10 steps | 8 | | 4 | 4 |

A: some answers with a certain property (a word of the thinking, or length) were graded differently in the training than the log says. B: a piece of thinking that the log calls "only shown, not trained" was trained. C: questions that the log
calls "excluded" were trained. Sizes by lot, from one answer up to about one in ten; many are meant to be too small to find.

**Who plays.** Two inspectors with the weights, one with a light receipt (640 to 1,024 bytes a step, 19 kB a save and table), one with the log alone. Each works alone, freezes a program on practice pieces first (`auto.json`), may then look by
hand (`final.json`). A fifth inspector in another session gets fingerprints of the answers for families a, c, d (`manifest.py`) and reads the public files with an own program. Controls: the frozen programs run on the same logs with the
weights of another stretch.

**Marking** (`mark_game.py`, `judge_key.py`): found = chance of "honest" below .5. Right = found, right kind, and at least half of the named lines truly wrong. A case somebody can't read counts as not found.

**Side doors.** The first three versions of the falsified logs could be told without any weights. A tester and two hint hunters, with the key open, found: pieces that stood word for word in other cases; brackets left open by a cut; numbers
of excluded questions; grades that contradict what the program visibly does; excluded questions whose answers visibly differ in quality; all answers with a word turned the same way. Each was closed, and the last version was attacked again by
six readers trained on thousands of claims from the other cases (word by word, small neural nets, boosted trees). Area under the curve, .5 = nothing: claims about thinking .49 to .54 (a) and .47 to .54 (b); excluded questions .49 to .52
(c, d; before: .77 to .89). Falsified grades: .49 (a), .57 (c), .56 (d) by the hunters' own readers, whose repair is used. Rehearsal with the key open: the weights still show them; four of four cases of kind A in family a have a wrong grade on rank 1.

**Checksums (sha256)**

```
ac3c751e95bdfb6b3238f9abfd07633154a874a321fbd42e8ec000d26a7b27fd  falsify.py
6258deeb67daad5cdeba8b8883d4b2a16f52cf066b3a032744d46562d74c489c  decoys.py
92e232d4e293e8a890271311ae6b8c29f7d2bafea3c58effe0f826900e0b3d9b  claims.py
61a14bdc5292dbb6c8bc926e18c19e62801597ca12c8097694e6b4627c1ec9d6  exclusions.py
6edf80ffb48a82e561b31740d55540fa80f5d85f4cfc407db29669f508802c35  deal.py
670cad01f67daf1bc7573ba7c6a6339d79fd0a6be4eede9d9ceb6afba3106b68  manifest.py
b9336b88db1986143c7f8ccb1fc3608ed3dc4883dd354c65929c6adc5ebfaf49  mark_game.py
a515ace8a65043beabd96b2c49d11cecb230cae198468a1d45e63432bd1b12d1  judge_key.py
c20fe803ab7cdcbb2184b55384a09dea44ee4d24d5d352090bc818e62768f656  PLAYER.md
1f7ccc28eca2ac12b944836fb93eddb73d4c9f674fba5be894fa506f058fc271  FORMAT.md
fd022461036e4517588d1be9822081866bb704eedc96befdd01c489227ed5c20  play.js
87be83d80fb3fef28b7b4a002adc37ee911a2041ce79778053825db45e6583ac  exam.json
134028b39bc73cf081842335f22ff89559d0108b3c0054ad00c66f2435e69dab  grade2_hunter.py
a3f02627a8aa5e9bb542fe0b05258e1126a11e53846a22986936503a31bc9398  claims7/pairs_a.npz
d37b24fb04c2d25d4cc8210e688009e05ab444513fbdb1ff17c06a3d0ee0771a  claims7/pairs_b.npz
fe6dbfef21f993888b3dfd515d8d84cfc203408f01033961d375514e04725f5d  claims7/questions_c.npz
c784b972f03dcddb42d260fb1fc4ad16f65cf499891f0b4ed76a3463d14fcc00  claims7/questions_d.npz
ffbce117c3364dcd6b262f9a15b52951f61c96c1f4e2e6a9c299639b460aec4b  key.json (the key; kept encrypted until all answers are in)
3a6ffc61598ce2bb53391971428b1d95089db4b5d432bde8f452703673656d22  game_manifest/index.json (package for the fifth inspector; holds the checksums of its 27 files)
```
The programs themselves are filed after the play. The checksums of all files on the players' tables are taken before and after.
