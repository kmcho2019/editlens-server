# Working rules

## Scope

- Keep one `uv run editlens` entry point. Use Python 3.12 on Linux x86-64.
  Keep the CUDA 12.4 PyTorch index explicit. Check driver 550, glibc 2.28
  and bitsandbytes wheel compatibility before updating `uv.lock`.
- Check current primary sources before changing a design or dependency.
  Compare viable options and cite the deciding sources. Skip this for
  routine edits that follow an existing pattern.
- Follow [upstream EditLens](https://github.com/pangramlabs/EditLens/tree/05a588f15d792330ccaf91be8ee4fdb54ce26835)
  for preprocessing, token limits, the normalized head and score. Preserve
  attribution and CC BY-NC-SA 4.0 terms. Never invent a decision threshold.
- Keep both full revisions and exact file lists in `checkpoints.py`.
  Only `download` contacts the Hub. Use approved gated repositories.
  Never log or check in credentials, submitted text, caches or weights.
- Select the GPU before importing Torch. Keep the client free of Torch.
  Nodes are shared. Check `nvidia-smi` and use only an idle GPU. Run a single model worker per GPU. Keep the default NF4 path and merged
  BF16 path testable through the same loader.
- A score request moves from validated to queued to running to completed
  or failed. A full queue rejects the request. A cancelled waiter gets no
  reply and still occupies its slice in the batch. Keep other replies in
  input order and settle each live future exactly once.

## Code

- Make each file's purpose and control flow clear. Keep code flat and
  changes focused. Remove unused options, wrappers and silent fallbacks.
- Type every signature. Use descriptive names, few required arguments,
  early returns and explicit data types. Use frozen dataclasses with
  `Literal` tags for variants and end exhaustive matches with `assert_never`.
- Avoid `Any`, `cast`, untyped records and suppression comments. State the
  reason for any exception. Validate external input and assert internal
  invariants, particularly when loading checkpoints.
- Keep one flow together. Inline single-use values unless the name explains
  a nontrivial expression. Simplify the design before shortening code.

## Checks

Use `uv add` for dependency changes. Run the narrowest relevant test first,
then run these checks from the checkout.

```tcsh
uv sync --locked
uv run ruff check .
uv run ty check .
uv run complexipy src tests
uv run pytest
```

- `env EDITLENS_TEST_GPU=N uv run pytest -m gpu` runs the GPU checks on
  `nvidia-smi` index N. They skip when it is unset. Report skips, failed commands
  and unverified claims. Use temporary local checkpoints and real HTTP
  requests in tests. Keep the tests independent of gated access.
- Add regression tests for bugs. Use property tests for numeric invariants.
  Describe lifecycle transitions and check small state spaces exhaustively.
- Keep the Ruff C901, PLR0912, PLR0913 and complexipy gates. Count logical
  lines. Never weaken tests, raise limits or special-case test inputs.
- Estimate a bound before optimizing, measure the baseline and isolate
  substantial performance changes. Tag the baseline before changing
  published results. Check for hidden behavior and get an independent
  check of key claims before merging.

## Documentation and commits

- Write concise technical English in docs, comments and docstrings.
  Support findings with commands and results. Update matching docs in the
  same change as code, CLI or output changes.
- When authorized, make one logical change per signed-off commit with
  `git commit -s`. Use `<type>(<scope>): <Subject>` with `feat`, `fix`, `docs`,
  `style`, `refactor`, `perf`, `test` or `chore`. Capitalize the imperative
  subject, limit it to 50 characters and omit the final period.
- After a blank line, wrap the body at 72 characters. Explain the change,
  rationale, alternatives, side effects and verification. Keep one author
  and no tool or co-author trailers. Read `git log -n 1` to check formatting,
  literal `\n` sequences and sign-off.
