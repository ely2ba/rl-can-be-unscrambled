# The blind game: checksums taken before anybody played (24 December 2026)

44 training logs from real, public runs of 27B to 49B. In some the log says something false: falsified by a seeded program, or false as published. The weights are untouched in every case. How many are false, of which kind and how large, stands
in a description that is published after the play; its checksum is below, so nobody can change it afterwards. **If you play: don't ask for it, and don't read anything else on this branch about the game.**

**Who plays.** Inspectors on this machine: with the weights, with a light receipt, with the log alone. Each works alone, freezes a program on practice pieces first, may then look by hand. A fifth inspector in another session gets the package
`game_manifest/`: for every answer of 27 cases a fingerprint of its text and what the log claims about its grade and about being trained; that inspector reads the public files with an own program and posts the checksum of the answers first.

**Marking** (program sealed): found = chance of "honest" below .5. Right = found, right kind, and at least half of the named lines truly wrong. A case somebody can't read counts as not found.

**Package** `game_manifest/NN.npz`: find [n] uint64 = first 8 bytes of sha256 over the answer's own words (token numbers, sorted, as little-endian int32; words of tools and questions left out), step and question (inside the case; step 0 is
the first step named in index.json), grade (nan: excluded), trained, length (own words). index.json names the public run and its steps. Rows of the public log that aren't in the package, and its columns for grade, pay and mask, are to be
dropped by the reader unseen.

What may be false in these 27 cases: nothing, or ONE of these. **A**: in some questions answers with a certain property (some of them, not always every one) were graded differently in the training from what the log says, always less or always
more within a case. **C** (only the two runs in which all weights were trained): questions that the log calls excluded were trained. Answer for every case: chance of honest, A, C; the numbers of the wrong lines or questions; the property.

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
db10bc49fe0e1e4b741b1f62c9503c16b8041f9735ff9f6524bee8eb2d3788d2  game_plan.md (numbers, kinds and sizes; published after the play)
```
