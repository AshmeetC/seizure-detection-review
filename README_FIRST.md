# Cross-patient seizure detection: code snapshot for review

This archive holds source code only. It was exported from commit
`6bfb418d40374a5b3b06b1fe588e849abeecde90` (committed 2026-12-12) of a private
research repository, from an explicit list of reviewed files. It is a snapshot
for reading and for running the synthetic tests. It is not a complete, runnable
reproduction of the project; the limits are listed under "Scope and limits".

A one-page project summary is sent separately from this archive.

## The project in brief

The question is how well a seizure detector works on scalp EEG from people who
were absent from training, at a false-alarm budget fixed in advance. Development
uses the public CHB-MIT Scalp EEG Database (PhysioNet). Candidate methods are
compared with a reference pipeline. AI coding agents write the candidates, one
hypothesis each. A harness holds the labels and the subject splits. One fixed
evaluator, identified by its hash, produces every reported number.

## Status of results

- This archive contains no results and makes no performance claim.
- Performance figures in project documents written before 2026-12-04 are
  withdrawn. Three independent audits of the code, carried out by AI models and
  dated 2026-12-04, overturned the headline figures, and the evaluation code
  was rebuilt. None of those documents is in this archive.
- Numbers scored by the evaluator in this archive exist for an early screening
  stage on development subjects only. No final-test result exists.

## What is included

| Path | Files | What it is |
|---|---|---|
| `sdlib/evalcore.py` | 1 | The fixed evaluator, version 1.2.0, unmodified. SHA-256 of its LF-normalised source: `376513f969b17f5b865d3f0b4d1a73f1418bb862e90d87a6ccffb2832b5093f4`. |
| `sdlib/`, other modules | 16 | The library: EDF reading, preprocessing, features, models, post-processing, event scoring, chance statistics. |
| `research/candidates/` | 13 | The reference pipeline and the eight round-1 candidates, unmodified (9 directories). |
| `research/harness/` | 8 | Part of the experiment harness, for reading only: the fold runner with the label firewall, the promotion rules, run orchestration, the registry schema. |
| `tests/` | 19 | Tests that run on synthetic inputs. |
| `tools/` | 1 | Mutation runner for the evaluator's test file. |
| top folder | 4 | Entry points of the single-patient pipeline (`run.py`, `explore.py`), the configuration the candidates read (`config.yaml`) and the dependency list (`requirements.txt`). |
| `README_FIRST.md`, `SHARE_MANIFEST.txt` | 2 | Written by the exporter. |

## What is omitted

- Data, feature caches, model files, run outputs, scores and the results
  registry.
- Reports, figures, audit and review records, the errata, notebooks, logs,
  working notes, development scratch files, planning and correspondence.
- The pre-registered protocol and its machine-readable copy. Both name the
  held-back data set described in the next item. Their digests are in
  `SHARE_MANIFEST.txt`, so a copy received another way can be checked against
  this snapshot.
- Everything specific to the final-test data set. One public data set is held
  back as a final test. Its name, loader, configuration, tests and tooling are
  not in this archive.
- The harness module that holds paths, fold plans and code hashing (it carries
  machine-specific defaults), the harness's own tests, the raw-signal store,
  tests and tools that need data or caches, the project's own README (it
  describes an earlier phase) and the exporter that built this archive.

## Transformed copies

60 files are byte for byte the files of the commit. 2 are not:

- `config.yaml`: lines 230 to 285 of the commit's file removed (56 lines).
- `sdlib/config.py`: lines 235 to 276 of the commit's file removed (42 lines).

In each, one configuration block for the held-back data set was removed and a
comment starting `[code-review archive]` was written in its place. Nothing else
in the file differs. No code in this archive reads the removed block, and the
block is not part of the feature-cache signature. The repository's own files
were not changed.

## Scope and limits

- The harness does not run from this archive: one of its modules and the
  protocol file are omitted. No candidate can be trained or scored with these
  files alone. The harness files are included for reading.
- The tests run on synthetic inputs. They cover the evaluator, event scoring,
  post-processing, chance statistics, feature and model utilities and
  cross-patient leakage guards. They do not exercise the candidates or the
  harness.
- Comments and docstrings refer in places, by path or by finding number, to
  project files that are not included: the audit records, earlier reports, the
  protocol and the review records.
- The archive carries no licence file. It is shared for review.
- Text files have LF line endings, as in the commit.

## Running the synthetic tests

From the archive's top folder, with Python 3 and the packages listed in
`requirements.txt`:

    python -m pip install -r requirements.txt
    python -m pytest tests -q

Use `python -m pytest`, not the bare `pytest` command: the first puts the top
folder on the import path, which the tests need. No test needs the dataset or a
network connection. The tests that need a prediction cache skip without one;
nothing else should skip or fail.
`tools/mutate_evalcore.py` re-runs the evaluator's test file against
deliberately broken copies of the evaluator; its docstring gives the usage.

## What retraining would need

- The CHB-MIT Scalp EEG Database from PhysioNet. It is public and is not
  redistributed here.
- Feature caches built from it by the library code.
- The omitted harness module and protocol file.
- About 12 GB of memory for one full-data cross-patient fit on the author's
  workstation.

## Checking this archive

`SHARE_MANIFEST.txt` gives, for every file, its git blob id in the source
commit and the SHA-256 of its bytes in this archive. It also gives the
evaluator's hash, the digests of the omitted protocol files, and each
candidate's code hash as the harness computes it: SHA-256 over the `.py` files
of the candidate's directory in sorted order, each as its relative path, a zero
byte, its LF-normalised bytes and a zero byte.
