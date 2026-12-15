# Contributing to ClearMap

ClearMap is an actively developed package and we welcome community development and involvement.
We are especially seeking people from underrepresented backgrounds in OSS to contribute their expertise
and experience. Code extensions, bug fixes and documentation updates are all welcome.

Many laboratories rely on ClearMap for published results: a change to detection, registration or statistics can
change the cell counts or vessel graphs in someone else's paper. The maintainers answer for every line they merge,
so they must be able to review it: a change is readable in quality (clear names, clean code) and in quantity (small
commits, small pull requests).

The code is owned by people. AI tools may help write it, but the project never depends on them: every line is one
the maintainers can understand, explain and change without any tool, so that the help can be withdrawn and the work
goes on. These guidelines exist to make that possible.

Questions: open an issue.

## Be terse: keep it simple (KISS)

A fix that matters is often a few lines if the problem is well understood. Well-chosen names and clean
code are concise and readable. Extract a function whenever a name makes the code clearer, even for a single use.
Generalise (parameters, base classes, options) only when real cases need it, not in anticipation (YAGNI).

## Design

New modules and larger changes follow the SOLID principles, agreed in the issue: one responsibility per class or
function, new behaviour added without rewriting what works, small interfaces, dependencies on abstractions rather
than on concrete classes. Code goes in the layer it belongs to. Simplicity wins a conflict: SOLID is a reason to
separate responsibilities, not to add layers a change does not need.

## Principles

Well-known names for the rules of this guide, and what each means in ClearMap:

- **The Dependency Rule** (Clean Architecture): computation does not depend on presentation. Pipelines, analysis
  and IO import without Qt; heavy optional dependencies (torch, graph_tool) are imported lazily.
- **Acyclic Dependencies Principle**: no import cycles between subpackages.
- **Small functions that do one thing** (Clean Code), with few arguments; several arguments of the same type are
  keyword-only.
- **Comments say why, not what**: the names say what.
- **F.I.R.S.T. tests**: fast, independent, repeatable, self-validating, timely (the regression test comes with the
  fix).
- **Make the change easy, then make the easy change** (Kent Beck, *Tidy First?*): a structural change goes in its
  own commit, before the change of behaviour.
- **Make it work, make it right, make it fast**: optimise last, with numbers before and after.
- **The Zen of Python** (PEP 20) and **PEP 8**: explicit is better than implicit; errors never pass silently. Raise
  the exceptions of `ClearMap.Utils.exceptions`, never a bare `ValueError`, and never cast data silently.
- **Not the Boy Scout Rule**: do not tidy code your change does not need. Tidying goes in its own CLEANUP commit or
  pull request.

## Before you write code

- **Open an issue first** for anything beyond a typo or an obvious fix of a few lines. Say what you want to change
  and why, and wait until a maintainer agrees on the approach. Please try to follow the official roadmap.
- **Reporting a bug**: use the bug report template. Give the ClearMap version (or commit), your OS, the full log and
  the smallest steps or data that reproduce the problem.
- Check the open issues and pull requests, and the development branch: the problem may already be known or fixed.

## Branches

- Fixes to the released version (3.1): open the pull request against `v3.1.x`.
- New work: against `v3.2.x`.
- Never against `master`, which only receives releases.
- To catch up with the target branch, choose "Update with rebase" in the menu next to the pull request's
  "Update branch" button. Not the button itself: it merges, and merge commits are refused. If GitHub reports
  conflicts, say so in the pull request and we will help.

## Size

- **A first contribution**: keep it small at first, and increase your contributions with time. Fewer than
  10 commits, each changing about 10 lines or fewer outside the tests, is a good start.
- **Later**: a pull request is reviewable in one sitting, as a guide under a few hundred changed lines outside the tests
  and about 10 commits. Larger work is split into a series of pull requests, planned together in the issue.
- One pull request, one purpose. Unrelated fixes go into separate pull requests.
- One commit, one logical change. As a rule of thumb, if its subject needs "and", split it.
- Order a series as: refactoring first, then the change of behaviour, then the wiring (config, GUI),
  then tests that stand on their own.
- Change only what the purpose needs. Do not reformat, rename or move code you are not otherwise changing.

## What does not belong in the repository

- Personal notes, logs, session transcripts, reviews, plans, draft emails.
- Experiment and benchmark scripts, their outputs and lists of hashes. Summarise the results in the pull request,
  and link to the scripts in your own repository if they are useful.
- Data files, local paths, credentials, generated or compiled files.

## Commit messages

Enable the hook once per clone: `git config core.hooksPath .githooks`. Every commit of a pull request is checked
against it, and a pull request with merge commits or work in progress (`WIP`, `fixup!`) is refused.

Subject: `PREFIX: area; what changes`, in ASCII, at most 120 characters. For example:

    BUGFIX: group analysis; the error on density maps of different sizes lists the map of each sample

Body: the cause, the fix and any change in results. Lines of at most 120 characters.

| Prefix | Meaning |
|---|---|
| BUGFIX | wrong behaviour fixed; comes with a test that fails without the fix |
| IMPROVEMENT | a light feature or a better implementation |
| FEATURE | a substantial new capability (agree on it in an issue first) |
| REFACTORING | restructuring with no change of behaviour |
| CLEANUP | dead code removed, tidying |
| UPDATE | follows an external change (API, dependency) |
| DESIGN | a deliberate change of behaviour or meaning; say why in the body |
| DEPRECATION | announces or removes an old API |
| PERFORMANCE | speed or memory; give the numbers before and after |
| DOCUMENTATION | docs, docstrings, comments |
| STYLE | formatting only |
| TESTS | tests and test infrastructure only |
| GUI | the Qt layer only, in its own commits |
| INSTALL | installation and packaging |
| CHORE | build, CI, repository maintenance |
| REVERT | reverts a commit; name its hash in the body |
| WIP | work in progress; squash or amend it before the pull request |

**The author is a person.** No session links or session trailers (`Claude-Session:` and the like). An AI tool may
be named as co-author (`Co-Authored-By:`), but the person who submits a commit answers for every line of it:
"the AI wrote it" is no excuse, so review it before you submit. The code is the record.

**Changes to results.** A commit that changes what ClearMap computes (counts, sizes, positions, intensities,
registrations, statistics) says so in its body and gives numbers before and after on a sample.

## Tests

- Add tests under `tests/`, next to the existing ones. Name them as sentences that state the rule, e.g.
  `test_density_maps_of_different_sizes_are_each_listed_with_their_own_size`. Prefer small realistic data over mocks.
- Run the tests for what you changed. Say in the pull request which ones you ran, on which OS, and which you could
  not run.
- A config change comes with its defaults (`ClearMap/config/defaults/`), its schema (`ClearMap/config/schemas/`) and
  the schema test (`tests/config/test_schema_validation.py`).

## AI-assisted contributions

We use AI coding tools ourselves and welcome contributions made with them. However, a **person** stays at the helm:

- **You are the author.** You have read and understood every line you submit, and you answer review questions
  yourself.
- **The help is reversible.** Without the tool, you and the maintainers can still read, test and change every line:
  no code that only the tool can explain or maintain.
- **A person decides what is submitted.** Agents do not open pull requests, issues or comments on their own.
- **Triage before you submit.** Do not point an agent at the repository and submit what it finds. Confirm each
  finding yourself, open one issue per real problem with a minimal reproduction, then fix the agreed ones in small,
  separate pull requests.
- Agent output that is not code to review (session logs, notes, plans, benchmarks) stays out of the repository.
- The size limits above apply as to everyone.

## What is closed without review

- Pull requests too large to review, or above the size guide without agreement in an issue.
- Pull requests against `master`, or that merge the upstream branch into the contribution.
- Pull requests that mix unrelated changes or carry the files listed under *"What does not belong"*.
- Changes to results with no stated reason and no numbers.

Closing is not a judgement on the idea. You are welcome to resubmit it following these guidelines.
