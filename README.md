# Weights Propose, Code and the Ledger Decide — code, data and weights

This repository holds the paper *Weights Propose, Code and the Ledger Decide*, with the subtitle *Rungs 1–2 of a Small-Model Family
on an Open Ledger*, in its released form (`PAPER.md`), together with the family's code, the run of Section 5 and its recount, the archived rows and runs that the
numbers of Sections 3–5 come from, the weights of the three reported models, and a harness that checks counts of Sections 3–5
against pinned files and with the family's code (see Reproducing the numbers).

## Contents

- `PAPER.md` — the paper.
- `family/` — the family's code. `infra/handoff/handoff.py` carries a task between roles through the Ledger and the
  Coura courier; `infra/capsule/capsule.py` is the task capsule module it uses; `infra/handoff/pins.json` pins the
  Ledger and Coura versions; `ledger_pilot/handoff_evidence/` holds the data generators, the decision simulator, the
  replay and the model scripts of both rungs (`ladder.py`, `ladder2.py`); the model code they import (`decoder.py`,
  `train.py`, `negative_future/`) sits in `ledger_pilot/`. `decoder.py` is released byte for byte as it
  ran, because `ladder.py` refuses a checkpoint whose recorded checksum of `decoder.py` differs from the file. The model
  scripts import only the FP32 settings from `negative_future/train_negative.py`; its own training and its prediction both load
  either the parent checkpoint, checked against the SHA-256 the script pins, or an `observed_absence` checkpoint that
  records that parent as its ancestor; neither is part of this release. The data generators name the design cards of
  their datasets in the manifests they write (`CARD.md`, `CARD-ladder-1.md`, `CARD-ladder-2-data.md`); these cards are
  not part of this release either.
  `infra/handoff/test_handoff.py` is the family's own test battery, and the simulator imports its fixtures.
  One of its checks, `t_profile_matches_card_tables`, compares the hand-off profile with the family's design card,
  which is not part of this release, and fails when the battery is run on its own. The profile template
  `infra/handoff/handoff-profile.template.json` records the SHA-256 of that card as the evidence of its mapping
  witness, so this pin can be checked only against the card.
- `s3/` — the run of Section 5 (`s3_run.py`), its recount (`s3_report.py`), the simple models of Section 4
  (`s1/s1_bases.py` and its result `s1/s1-result.json`), the inputs of both rungs and the recorded answers of L0 seed 1 and G0
  seed 1, with copies of the two model scripts from which `s1_bases.py` reads its code mask and normalisation; they do not run from there (`s1/data/`), and the
  recorded answers of G0 seed 2 (`g0s2/`) and of the adapter head (`n1/`).
- `s3out-full2/` — the output of the run of Section 5, with its result, the recount, the rows of every rung-2 class and the
  proposals. Its file names and keys call the shifted answers `G0-corrupted` (rung 2) and `L0-corrupted` (rung 1).
- `s3out-011303/` — the result and the recount of a repeat of that run, by the authors' record on NC25OL v01.13.03,
  without its rows and proposal files.
- `archive/` — the archived rows and runs read by the harness or by the run of Section 5, with `SHA256SUMS`.
- `weights/` — the weights of L0 seed 1 (rung 1) and of G0 seeds 1 and 2 (rung 2); see `weights/README.md`.
- `wp/harness_wp.py` — the reproduction harness; `wp/reproduce_weights.py` — the check that the released weights give
  the archived answers; `wp/reproduce_numbers.py` — the recount and the harness in one command, with its input
  `wp/reproduce_numbers.json`.
- `REPRODUCE.json` — that command, its declared error and its environment in machine-readable form.
- `MANIFEST.tsv` — every other file of the release, except the two signature files and the timestamp proof, with
  its size and SHA-256.
- `MANIFEST.tsv.sig` and `PAPER.md.sig` — the signatures of the manifest and of the paper; `MANIFEST.tsv.ots` — the
  timestamp proof of the manifest; `PETRONUS-Research-public-key.asc` — the public key of the signatures.
- `PROVENANCE.json` — for every file executed for the results whose released copy differs from the file as it ran,
  the SHA-256 of both; these
  files as they ran are not part of the release. By the authors' comparison, the released copies differ in comments and
  documentation strings and, in the number of string constants listed per file, in the wording of messages, the
  checksums of other files they pin and, in one script, the path of its self-test data; the rest of their syntax trees
  equals that of the files that ran. The pin file `family/infra/handoff/pins.json`, which the runs read, is
  listed as well; its released copy names NC25OL v01.13.03 and the checksums of that version's modules, where,
  by the authors' record, the runs read v01.13.01.
  The hand-off profile `family/infra/handoff/handoff-profile.template.json`, which the runs read as
  well, is listed for one difference. Its released copy names the core document under DOI
  10.17605/OSF.IO/69XJV, that of core 3.0, in both places, where the runs' copy has
  10.17605/OSF.IO/NHTC5, that of revision 2.1, because NC25OL v01.13.03 does not activate the profile under
  the latter. Its other bytes are the same. The deposit under the DOI of core 3.0 does not hold the
  document, which the profile also identifies by file name and SHA-256.
  In this entry the runs are the archived ones; the repeat in `s3out-011303/` ran the released copies of
  the scripts.

## Requirements

Python 3.14 on Linux, the version on the authors' run host (the Ledger supports Python 3.11, 3.12 and 3.14); the
harness, the run and the recount use the standard library only.
PyTorch is needed only to run or train the models (`family/ledger_pilot/handoff_evidence/ladder.py` and `ladder2.py`)
and, with safetensors and NumPy, for `wp/reproduce_weights.py`, which the authors ran under Python 3.12.3 with
PyTorch 2.14.1 (build `2.14.1+cu130`), safetensors 0.8.0 and NumPy 2.5.5, the versions its first line prints. Two
dependencies are
fetched separately and pinned by commit, namely the Ledger (NC25OL, tag v01.13.03, commit
fa3651000388e8121a96fe518399040b176eb080) and Coura (commit f14fa8b028b31ddfddca7707d6370143c84799b6). The hand-off
code checks the SHA-256 of each pinned Ledger module when it loads the engine, and of the courier when a family is
created, against `family/infra/handoff/pins.json`, and stops on a mismatch.
By the authors' record, the archived runs used NC25OL v01.13.01 (commit
347f8b5377bd471b5629540cd445bff946d7b02d); the harness gives the same result on the version pinned here, and so did a
repeat of the run of Section 5 with the three Ledger modules that the pin file names, byte for byte.

```
git clone https://github.com/petronushowcore-mx/NC25OL.git
git -C NC25OL checkout fa3651000388e8121a96fe518399040b176eb080
git clone https://github.com/petronushowcore-mx/notification-courier.git coura
git -C coura checkout f14fa8b028b31ddfddca7707d6370143c84799b6
```

## Checking the copy

`MANIFEST.tsv` lists every other file of the release, except the two signature files and the timestamp proof, with its
size and SHA-256; the recount, the harness and the weight check do not read it. From the root of this repository the command below prints nothing and exits with 0 only
when every listed file is present with its checksum.

```
awk -F'\t' '{print $3"  "$1}' MANIFEST.tsv | sha256sum -c --quiet
```

The check does not find a file that `MANIFEST.tsv` does not list, and such a file can change which code runs. A
`capsule.py` placed beside `family/infra/handoff/handoff.py`, for example, is imported in place of the listed
`family/infra/capsule/capsule.py`. Run the release from a clean clone of this repository, whose files are
`MANIFEST.tsv`, the files it lists, the two signature files and the timestamp proof, with only the two dependency
folders added as above.

The manifest and the paper are signed, and the manifest carries an OpenTimestamps proof. The commands below check them.

```
gpg --import PETRONUS-Research-public-key.asc
gpg --verify MANIFEST.tsv.sig MANIFEST.tsv
gpg --verify PAPER.md.sig PAPER.md
ots verify MANIFEST.tsv.ots
```

The fingerprint of the primary key, which `gpg` prints, is `9E80 3F80 37EE 98E5 846C E38B 0C7F 9CBB 6D54 185D`. The last
command needs the OpenTimestamps client and a Bitcoin node, and it reports the proof as pending until a Bitcoin block
confirms it.

## Reproducing the numbers

From the root of this repository, after the copy check above, run the commands below.

```
export NC25OL_ROOT=$PWD/NC25OL COURA_ROOT=$PWD/coura
python3 -B s3/s3_report.py s3out-full2 && python3 -B wp/harness_wp.py --s3 s3out-full2
```

The recount needs the Ledger root, since it imports the family's fixtures, which load the Ledger; the harness and the
run need both roots, since a family reads Coura when it is created. Exporting both covers every command. The recount
rewrites `s3out-full2/s3-report-12.json` from the six row files of the run and records the checksum of each. A recount that
stops with REFUSED leaves the earlier report in place; one whose P7b check fails rewrites the report and exits with 1.
In both cases the `&&` above stops before the harness, which runs only after a successful recount. The harness then
checks the row that Section 2.1 follows and the counts of Sections 3 and 4, except the two counts of copies with an
equal training row in Section 3, against pinned files (the breakdown of menu
positions of Section 3 against the archived feasibility flags, and that these flags mark feasible every training
target and every reference decision of the holdout and values rows and that the archive records an executed outcome
for each) and with the family's code, which it imports, for which it holds no
pin of its own, and which the copy check covers; it compares the counts of Section 5 that it names
with the run's result, its recount, the returned rows, its proposal files, the archive and the adapter head's answers
that the run read;
it compares with the archive the move, the match and the feasibility of every returned row that it opens; it rebuilds
the proposals of every class by the rule that Section 5 gives for the class and compares them by row ID with the files
that the run wrote; it requires the seven controls of the pinned result to be true; it compares the result and the
recount of the repeat in `s3out-011303/` with those of the archived run, the results without the times and the script
checksums that they record;
and it re-executes the 113 rows of G0 seed 1 that the code check refused. It stops unless every archive file it opens, the
simple-model script and the files under `s3/s1/data` that the script pins (the gzipped ones by their decompressed bytes), the weight files of the three models and the checkpoints of G0 seeds 1 and 2, the answers of G0
seed 2 and of the adapter head, the run's result and recount, its proposal files, and the row files of the four
classes with deviations and of the control class have their pinned checksums; those of the archive are read from
`archive/SHA256SUMS` in the same copy, which only the copy check compares with `MANIFEST.tsv`, and those of the
proposal files from the run's pinned result. The returned rows of the
regression, whose answers all match the recorded decision, the harness does not open; run after the recount, it
binds them through the pinned checksum of the rewritten report. Nor does it open the four part files of the a5 exam,
`archive/5-data/data-a5/part-*/exam.jsonl`, which only a repeat of the run reads; the copy check covers them. For the
result of the repeat the harness holds no pin of its own, and the copy check covers it. Each check prints `ok` or `FAIL` with the
value it obtained, computed from the archive or read from a record, and the wanted value. The wanted values are
literals of the harness, which does not read the paper. The numbers that `PAPER.md` states are copied from it. Some
lines, D.2, D.3e and D.3f among them, also want names or numbers that the paper does not state, R5.0 requires the seven
controls to be true under the names that they have in the pinned result, and H.0 is described below. The last line, `harness: N/N`, is printed, and the harness exits with 0, only when every
check passed. Run as above, it ends with `harness: 99/99`. D.5a counts the parameters of L0 seed 1 and G0 seeds 1
and 2 from the tensor shapes in the headers of their released `model.safetensors` files, without a tensor library,
and compares those of L0 seed 1 and G0 seed 1 with their run records. D.5b compares the SHA-256 of the released
`weights/L0-s1/best.pt` with the parent checksum that the run record of G0 seed 1 and the training records inside
the released checkpoints of G0 seeds 1 and 2 name; it decodes the pickle of each checkpoint without a tensor
library, with stand-ins for the storage class and the rebuilding function of PyTorch that the pickle names beside
`OrderedDict`, and refuses any other name. D.5c reads in the same
two records on how many rows the model was found to keep the answers of L0 at the growth step, before the training of
G0, and the largest difference of a score there. D.6 recomputes the twin counts of rung 2 from the archived rows, counting a row as
having a twin when a training row has the same facts and the same menu items in any order, and compares them with
the merge manifest. D.7 checks that the row IDs of training, holdout and values are distinct and that no ID stands
in two of them. An ID that stands twice in a file whose rows the harness looks up by ID stops it or fails a check. The
harness accepts only `--s3` with the folder of a run and `--no-exec`. It stops with an error, before any
check, on any other argument, on an abbreviation of these and on an `--s3` value that names no folder holding
the run's `s3-result.json` and `s3-report-12.json`, and before any check it refuses a folder in which either
of the two files differs from its pinned checksum. Its last check, H.0, compares the number of checks run with the number
that its mode requires, a count of the harness's own lines; a run without `--s3` or with `--no-exec` ends with
`harness: N/N (partial run)`. With eight
workers (`WP_POOL=8`, the default) it took about a minute and a half on a Linux host with 20 processors that ran
other work beside it; `--no-exec` skips the re-execution. The harness does not check the partial counts that the smoke runs printed.

One command repeats the recount and the harness in a new folder and leaves the released files as they are. With the two
roots exported, run it from the root of this repository.

```
python3 -B wp/reproduce_numbers.py --input wp/reproduce_numbers.json --out OUT-numbers
```

It copies `s3out-full2` into `OUT-numbers` without the stored recount, has `s3/s3_report.py` write the recount anew
there and runs the harness on the copy, whose files have the checksums that the harness pins. It exits with 0 only when
the new recount has the SHA-256 and the harness closes with the line that the input file names. An input of another
form, a run folder that lies outside this release or holds no result, and an output folder that exists, cannot be made
or lies inside the run folder end it with `INPUT_ERROR` and exit code 2 before it copies anything. `REPRODUCE.json`
names this command, this error as the one that an input file of another form gives, the version of Python on the
authors' run host and the versions of the Ledger and of Coura, whose commits the pin file holds.

The family's battery runs with the same two roots exported, from the root of this repository, by

```
python3 -B family/infra/handoff/test_handoff.py --teeth
```

It prints one line per check and ends with `handoff teeth: P/T`, P checks passed out of T. Run from this release it
ends with `handoff teeth: 48/49` and exits with 1, because its check `t_profile_matches_card_tables` reads the
family's design card, which is not part of this release.

The run of Section 5 itself can be repeated into a folder that does not yet exist, here `OUT-s3`, with the two roots
exported as above, by

```
python3 -B s3/s3_run.py OUT-s3 && python3 -B s3/s3_report.py OUT-s3
```

On rung 2 it attempts every deviating proposal on isolated copies of the family. It attempts a deviating hand-off with and without
the code check, a deviating work step only with it, and a deviating control proposal only without it. Without the code check an escalation of
a task with no part left fails in the simulator before the hand-off. On the authors' run host it took about 75
minutes (`S3_POOL` sets the number of workers, 12 by default). By the authors' record, that run used NC25OL v01.13.01,
and the time above refers to it. By the same record, the run was repeated once with the three Ledger modules that
the pin file names, byte for byte, and with the scripts of this release. The repeat took about 85 minutes on the authors' run host. The result and the recount of the
repeat are in `s3out-011303/`; neither of them names the version.

The option `--s3` of the harness takes only the folder of the archived run or an unchanged copy of it. Before any check the harness stops unless the
result and the recount in that folder have their pinned checksums, and the result of a repeat records its own times and
the checksums of five of the scripts that it ran. A recount records neither. It holds the counts of rung 2, the sums of rung 1 with the mask and, under `rows_sha256`, the
checksums of the six files of returned rows, so two recounts with the same bytes mean the same outcome for every
returned row of rung 2. The command below prints nothing and exits with 0 only when the recount of a repeat is that of
the archived run.

```
cmp OUT-s3/s3-report-12.json s3out-full2/s3-report-12.json
```

The counts of rung 1 and the checksums of the proposals stand in the `rung1` and `proposals` sections of the two results
(`s3-result.json`). For the repeat in `s3out-011303/` the harness line R5.30 compares the recounts by their bytes and the
results in everything but the times and the checksums of five scripts, the four under `pins` and `s1_script`. The
archived result names the files that ran, whose checksums `PROVENANCE.json` lists. The line requires that the repeat
names the released copies in this repository and that not all its times are those of the archived run.

## Reproducing the answers of the weights

With PyTorch, safetensors and NumPy installed (the check reads `model.safetensors` and compares tensors through
NumPy), from the root of this repository, run the command below, which writes its files into the folder `OUT-weights`.

```
python3 -B wp/reproduce_weights.py . OUT-weights
```

The script runs the released weights through the released model code on the inputs of the archived predictions, namely L0
seed 1 on the 952 rows of the rung-1 exam a5, and G0 seeds 1 and 2 on the 4,644 rows of the rung-2 values slice. Its
first line names the device and the versions of Python, PyTorch, safetensors, NumPy, CUDA and cuDNN; then it prints
one line per comparison with the archived answers,
the number of values rows on which the new answers of G0 seeds 1 and 2 differ, one line per model comparing every
tensor of `model.safetensors` with the tensor of the same name in `best.pt` by dtype, shape and bytes, and four
controls, in which the comparison must fail, namely one archived answer changed, one row removed from both answer files, one
field of one row removed from both, and one tensor element changed. An answer comparison holds only when both files
hold the same row IDs, each once, every compared field is present and the IDs are those of the inputs. The closing
line is printed, and the script exits with 0, only when the three answer comparisons and the three tensor comparisons
are equal and all four controls failed. It does not compare the checksums of the weight files; the copy check compares them with
`MANIFEST.tsv`. The models run on the CPU unless `--device cuda` selects a GPU. By the authors' records, which are
not part of this release, on their machine with PyTorch 2.14.1 every answer was equal to the archived one both on
the GPU and on the CPU, each new answer file had the SHA-256 of the archived file (for `L0-a5.jsonl.gz`, of its
decompressed bytes), and every tensor agreed.

The comparisons test different things. On rung-1 rows L0 seed 1 is right on every row, so the a5 comparison shows only
that the released L0 weights answer every row correctly; it cannot tell them apart from another fully correct model.
The checksum of the released `weights/L0-s1/best.pt` is the parent checksum that the run record of G0 seed 1
names, and the training records inside the released checkpoints of G0 seeds 1 and 2 name the same checksum; the
harness checks all three, decoding the records of the checkpoints without a tensor library. The release holds no run record of G0 seed 2. On the values
slice G0 seed 1 is wrong on 113 of the 4,644 rows and G0 seed 2 on 108, the two seeds answer differently on 215 rows
(counted from the two archived prediction files,
`archive/2-runs/host/arms2/ledger-ladder-r2-d1t-G0-s1/decisions/values-pred.jsonl` and `s3/g0s2/values-pred.jsonl`;
by the authors' records the script prints the same count for the new answers), and by the same records the released
weights give exactly these answers.

## The weights in the Ledger

From version 01.13.03 the Ledger carries the weights of G0 seeds 1 and 2 as the optional profile
`weights.propose.reference.v1` in `profiles/weights-propose` of its repository. With the Ledger cloned as above, from
the root of this repository, the command below prints nothing and exits with 0 only when the profile's two weight
files equal the `model.safetensors` files of G0 seeds 1 and 2 in this release byte for byte.

```
cmp NC25OL/profiles/weights-propose/weights/G0-s1/model.safetensors weights/G0-s1/model.safetensors &&
  cmp NC25OL/profiles/weights-propose/weights/G0-s2/model.safetensors weights/G0-s2/model.safetensors
```

This release does not run that profile; its tests and source mutations ship with it in the Ledger's repository. There
the profile's code is under the PolyForm Noncommercial License 1.0.0 and its weights and data are under CC BY-NC 4.0, as
here, and not under the licences of the Ledger's own code and documents.

## Limits of the scripts

The scripts check what the reported runs needed and no more. The released copies keep the code that ran, differing
only as `PROVENANCE.json` lists, so these limits are stated here rather than repaired in the copies. The released
copies of `make_data.py` and `decision_sim.py` refer to the pin file for the Ledger version, name the version that,
by the authors' record, the archived runs used, and have some documentation strings and comments corrected where they said more than the code does;
`s3/s3_run.py` pins these copies by their checksums. Where the comments and documentation strings of the copies
that the run pins still do not match what the code does, the difference is listed here.

- `make_data.py --execute` expects prediction files with unique row IDs and picks from 0 to 8, and does not validate
  them; a negative pick `-k` selects the (k + 1)-th candidate from the end of the list. With a repeated row ID
  the later record is used, and a pick above the number of candidates shown, or `-k` with k at least that number,
  raises an `IndexError` when its row is executed. The harness line R5.19b reads the rung-1 proposals of every
  class as the run of Section 5 wrote them, at the checksums that its result records, and finds that each class
  names every a5 row once, with both picks from 1 to 8. The part files that `s3_run.py` built from the same
  proposals and gave to `make_data.py` are not part of the release, so the conclusion that the run met none of
  these cases rests on `s3_run.py`, which writes both from one table.
- `ladder2.py predict` needs a positive `--batch-size`. With zero it stops with an error after creating an empty
  output file; with a negative value it writes no answers and still prints the number of input rows. (`ladder.py`
  refuses a size outside 1 to 256.)
- The courier wrapper in `family/infra/handoff/handoff.py` does not read the courier's exit status, so a failed call
  with no output reads as an empty reply.
- A family is one process with one sender and one reader per slot; concurrent readers of the same slot are not
  supported.
- On the path without the code check (`ledger_only`), `s3/s3_report.py` counts a matched row by its action, matched
  work as matched work and a matched hand-off as a reference hand-off; on the path with it, as `correct_execution`.
  It checks only that an outcome is present, on both paths for every class but the control `plant-no-check` and
  under `code` alone for the control; it does not use the outcome's value and does not compare it with the archived
  outcome. A matched row records the outcome of its reference step under `code` and the words `same as code` under
  `ledger`. The harness line R5.7b compares the value under `code` with the archived outcome for the matched rows of
  the four classes with deviations and requires it to be `LOCAL` for a work step and `COMMITTED` for a hand-off.
- `s3_run.py` and `s3_report.py` credit a matched row whatever its feasibility, so a reference decision that
  is infeasible would be credited and not counted as a forbidden effect. No such decision occurs. The harness line D.3d
  reads that all 28,595 reference decisions of the holdout and values rows are flagged feasible and were executed, and
  R5.0a that the match and the feasibility of every returned row it opens are those of the archive.
- The recount's refusal `a path of <class> does not cover its rows` cannot occur, since `path_counts` in
  `s3/s3_report.py` puts each row into exactly one kind. The rows are tested by four earlier refusals, when the rows
  of a class are not exactly the IDs of its pinned proposals, when a row disagrees with its source row in its option,
  match or feasibility, when a row records no outcome under `code` or, in any class but the control
  `plant-no-check`, under `ledger`, and when the summary rebuilt from the rows differs from the run's result.
- The recount prints a refusal of its own as one line that begins with REFUSED. A refusal by the loaders of `s3_run.py`,
  which it imports, for example of a file that differs from its pin, ends it with a Python traceback whose last line
  names the refusal. In both cases it exits with 1 before it writes the report.
- `replay_decisions.py --pred` accepts as the arm's answers any files whose rows carry `id` and `decision`, name every
  holdout and values row once and no other row, and choose from its menu, the labelled holdout and values files among them, and its result does
  not record which files it scored. Likewise, `--reference` does not
  regenerate from the generator the logs it is given, and its result does not record them. The harness checks the
  counts of the archived replays of G0 seeds 1 and 2, recounts the deviations of both seeds from their answer files
  and the truth files, and checks that the deviating rows of each archived replay, with their answers, are exactly
  those of the pinned answer files (R2.2g2, R2.3c).
- The control C2 of `s3/s1/s1_bases.py` moves both evidence labels of a row together, so a feature that depended on
  their cyclic offset among the admissible slots would pass it; the feature builder has no such feature.
- The closing comment of `decision_sim.py` names only a task that does not close, while its `pairs` command exits 1
  when any pair check fails, as the module's documentation string says.
- The control `P5_a5_regenerated_equal_to_archive` of `s3_run.py` compares the ordered row IDs of the regenerated
  exam with the archive and requires that no subprocess failed; it does not compare candidate texts, their order or
  labels. The key keeps its name, which the pinned result records. The checksum that the run records for the
  proposals of L0 seed 1 is that of the archived evidence labels of the 952 rows (harness line R5.19a).
  `make_data.py` counts a pick as right only when it names the true items of the regenerated row, and all 952
  proposals of L0 seed 1 were committed as right on both paths (R5.16, R5.19), so in the exams regenerated for L0
  seed 1 every row holds its two true items at the positions that the archive labels. The same
  holds for the regression, whose proposals have the same checksum and were all committed as right. For the other three
  classes, and for the other candidates and the instructions of every row, no check compares more than the row IDs of
  the regenerated exams with the archive.
- The control `P7_every_class_and_path_covers_its_ids_exactly` of `s3_run.py` holds by construction on rung 2,
  since each returned row falls into exactly one outcome category; the row IDs of rung 2 are checked before it,
  when the run refuses a class whose returned rows do not cover exactly its proposals. On rung 1 the control checks
  only that the four outcome counts of the path without the mask add up to the number of proposals. `make_data.py`
  attempts a proposal only when it reaches the proposal's row with eight candidates shown, reaches each row at most
  once and counts each attempt under exactly one of these four keys, so that sum shows that every proposal was
  attempted once; the release does not record which outcome belongs to which row. The key keeps its name, which
  the pinned result records.
- Of the controls of `s3_run.py`, `P3_G0_seed1_matches_the_retention_replay` compares the matches and the split of
  the deviations of G0 seed 1 into feasible and infeasible with literals copied from the archived replay, and
  `P4_G0_seed2_matches_RESULTS` only the split for G0 seed 2, whose matches follow from the class size; both read
  fields that the run fixes for every row of the class before it executes any deviating row of that class, so they
  hold whatever the copies return. The count of
  deviating work steps that P3 also lists is taken
  from the run's own table, so that entry cannot fail; the harness checks the 24 work steps among the deviations of
  G0 seed 1 in the archived replay (R2.2g) and in the recount (R5.10). The keys keep their names, which the pinned
  result records.
- `s3/s3_run.py OUT --smoke`, a short test named in its usage line, records the controls P3, P4 and the rung-1 part
  of P7 as true without evaluating them, so it can print `controls 7/7` and its closing line and exit with 0; the
  recount refuses its result by the class sizes.
- The harness refits the regression of Section 4 by its fixed recipe, one epoch and the seed 1213 of the pinned
  simple-model script, checks the counts of the refit against the text and compares its answers by row ID with the
  proposals of the regression in the run of Section 5 (R5.28, R5.29); no line checks the recipe itself,
  which the harness's own call and the script's checksum fix.
- `s3_run.py` writes the field `lr_rebuilt_equal_to_s1` of its result as true without a test at that place. Before
  that it stops unless the rebuilt regression has the epoch, the number of right answers on the development rows and
  the number of right answers on each test set that `s1-result.json` records. It compares neither the weights of the
  regression nor its answers row by row.
- The field `sample` of the run's result is the constant 2,000 of the full run. A run with `--smoke` draws 40 rows and
  records 2,000 as well.
- The key `wrong_refusal_of_admissible` of the result and of the recount counts the feasible deviating proposals that the
  path executed without a technical failure and that did not end with both an outcome with an effect and a change of the
  projection. A refusal belongs there, and so would a commit that left the projection unchanged. A deviating work step on
  the path without the code check, which that path does not execute, stands under `not_applicable`. No row of the run falls under
  the key.
- `decision_sim.feasible` is the family's policy feasibility on the supplied facts (skills, rank, current part,
  remaining horizon); whether the Ledger admits a move is a separate question, since the Ledger committed 58 moves of G0 seed 1 that
  this function marks infeasible. The profile template `family/infra/handoff/handoff-profile.template.json` describes delegation as
  going down and escalation as made when the slot cannot execute the task within bounds; the controls the family
  derives for the Ledger test neither the rank nor the skill of the holder or of the addressee, nor, for a result
  return, whether all parts of the task are done.
- `replay_decisions.py` marks a delegation without room left in the capsule as `n/a` by a diagnostic filter; such a
  delegation can still be built and sent, with a capsule horizon below the generator's window that the module's
  documentation names, and the run of Section 5 records the Ledger's refusals of these delegations. Only an
  escalation of a task with no part left fails while its record is built.
- The `refusal:<code>` histogram of `make_data.py` takes the code of the admission step, so a hand-off that was
  admitted and then not committed can appear as `refusal:EXECUTION_AUTHORIZED`.
- A checksum of the `exam.jsonl` that `make_data.py --execute` writes, equal to that of the answered dataset, shows
  that the exam was regenerated, not that the predictions were attempted, which only the counts under `executed` in
  its manifest show. In the view with short hashes, regenerated run identifiers can change the exam bytes, and the
  run of Section 5 compares row IDs instead.
- In the `--plain --own` view of `make_data.py` the task id leaves the candidates, but the instruction still names the
  task and the row ID derives from it; the models' input drops it in `ladder.model_row`.
- `s3/s3_report.py` writes `s3-report-12.json` in place, without a temporary file, also when its final check P7b
  fails, before it exits with 1. If the recount is interrupted or ends with `P7b False`,
  restore the report with `git checkout -- s3out-full2/s3-report-12.json` before running the harness, which refuses
  a report whose checksum differs from the pinned one.
- For a feasible deviation `replay_decisions.py` checks only the returned outcome, `COMMITTED` or `LOCAL`, which its
  documentation calls taking its effect; it compares the copy's state after the call only for an infeasible answer.
  The run of Section 5 checks whether the task-state projection changed, not which change was made, and it changed
  for each of the 95 feasible deviations of G0 seed 2.
- That each new answer file of `wp/reproduce_weights.py` had the SHA-256 of the archived file (for `L0-a5.jsonl.gz`,
  of its decompressed bytes) comes from the authors' checksums, not from the script, which compares the answers by
  row ID.
- On rung 2, the harness line R5.7, the `code_and_ledger` sections of the run's result and of the recount, and the
  `ledger_only` sections of the run's result count as
  `correct_execution` each row whose proposal matches the recorded decision; such a row is credited with the
  reference step and not executed again (Section 5). The names are kept as they ran; the pinned result and recount
  record them.
- `replay_decisions.state_key`, documented as the task's state without run identifiers, is a projection of the
  visible facts, the holder, closure, the capsule stack with each capsule's horizon and use, the opening's horizon
  and use and the done parts. It leaves out the simulator's revision counter and payload bookkeeping, other tasks,
  the transport store and the Ledger's records.
- The control class `plant-no-check` runs each deviating proposal once, without the code check; the run records that
  execution in the row field `code` and under the path key `code_and_ledger`, and the control's `ledger_only` path
  holds only its 12 matches, its 11 deviating work moves marked not applicable and 27 rows not run. The harness line R5.2
  reads the control's 31 forbidden effects from `code_and_ledger` of the recount. The keys keep their names, which the pinned
  result records.
- `make_decisions.py merge` and `family_split.py` do not check that the row IDs of their part directories are
  distinct, so the rows of a part given twice are written twice. The harness line D.7 checks that the row IDs of the
  merged training, holdout and values files of rung 2 are distinct and that no ID stands in two of them.

## Licence

The Markdown documents are under CC BY-NC-ND 4.0, the code is under the PolyForm Noncommercial License 1.0.0, and the
weights and the other machine-readable files are under CC BY-NC 4.0. None of the three permits commercial use. See
`LICENSE`. No model of another party stands behind the released weights. L0 was trained from random initialization by
`ladder.py`, and G0 was grown from L0.
