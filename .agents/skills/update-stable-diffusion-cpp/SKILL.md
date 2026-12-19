---
name: update-stable-diffusion-cpp
description: >-
  Pulls and updates the sys/stable-diffusion.cpp git submodule (and its nested
  ggml submodule) while rebasing local submodule commits onto upstream, fixes
  any Rust binding breakages, builds diffusion-rs in release mode with the
  hipblas feature, and proposes how to expose new upstream public API features
  in the Rust bindings. Use this skill whenever the user asks to update, pull
  up, sync, or bump sys/stable-diffusion.cpp.
---

# Update `sys/stable-diffusion.cpp` Submodule

Follow this procedure when pulling up `sys/stable-diffusion.cpp` to the latest upstream commits.

## 1. Pre-flight Inspection

1. Check git status, active branches, and remotes in the root repository, `sys/stable-diffusion.cpp`, and `sys/stable-diffusion.cpp/ggml` so no uncommitted work is lost (avoid `git submodule` commands on Windows since they spawn `sh.exe`, which can fail in sandboxes; use `git -C ... rev-parse` directly):
   ```powershell
   git status
   git branch -vv
   git -C sys/stable-diffusion.cpp status
   git -C sys/stable-diffusion.cpp branch -vv
   git -C sys/stable-diffusion.cpp remote -v
   git -C sys/stable-diffusion.cpp/ggml status
   git -C sys/stable-diffusion.cpp/ggml branch -vv
   git -C sys/stable-diffusion.cpp/ggml remote -v
   ```
   Confirm that:
   - All three repositories are checked out on their `fork` branch (not detached `HEAD` or `master`).
   - `origin` still points to upstream (`leejet/stable-diffusion.cpp` and `ggml-org/ggml`), while `eifert` points to the user's forks. (On a fresh `--recursive` clone from `eifert`, `.gitmodules` sets `origin` to `eifert/...`, so re-point `origin` to upstream and add `eifert` before fetching.)
2. Record the current upstream tracking ref, pinned `ggml` commit, and local commits before fetching:
   ```powershell
   git -C sys/stable-diffusion.cpp rev-parse origin/master
   git -C sys/stable-diffusion.cpp log --oneline origin/master..HEAD
   git -C sys/stable-diffusion.cpp rev-parse origin/master:ggml
   ```
   Save the old `origin/master` commit hash as `<old_upstream>` and the old pinned `ggml` commit hash as `<old_ggml>`. Then record any local `ggml` commits on top of `<old_ggml>`:
   ```powershell
   git -C sys/stable-diffusion.cpp/ggml log --oneline <old_ggml>..HEAD
   ```

## 2. Fetch Upstream and Rebase Local Submodule Commits

1. Fetch the latest upstream commits in the submodule:
   ```powershell
   git -C sys/stable-diffusion.cpp fetch origin
   ```
   *(If running in a sandbox without network access, run `git fetch` outside the sandbox.)*
2. Drop the isolated tip commit `chore(fork): point ggml submodule to eifert fork` (which updates `sys/stable-diffusion.cpp/.gitmodules` and the `ggml` gitlink) before rebasing so upstream `ggml` bumps do not cause gitlink conflicts mid-rebase (it will be re-created after rebasing `ggml`):
   ```powershell
   # Only if HEAD is `chore(fork): point ggml submodule to eifert fork`
   git -C sys/stable-diffusion.cpp reset --hard HEAD~1
   ```
   Then rebase all remaining local commits in `sys/stable-diffusion.cpp` (`fork`) onto `origin/master` (never merge):
   ```powershell
   git -C sys/stable-diffusion.cpp rebase origin/master
   ```
3. Apply **upstream precedence** while rebasing every local commit (both when resolving conflicts and when auditing commits that replay cleanly):
   - **Upstream takes precedence**: When an upstream commit already fixes or implements something that a local commit also did, keep the upstream change instead of the local version.
   - **Partial overlap (adapt)**: If a local commit contains additional changes beyond what upstream fixed, keep upstream's change for the overlapping part, keep only the additional local part, and commit with an adapted commit message that accurately describes only what remains (either commit the staged resolution with the adapted message before continuing with `git -C sys/stable-diffusion.cpp rebase --continue`, or amend/reword the commit afterward).
   - **Complete supersession (skip)**: If the upstream change completely supersedes a local commit, skip that commit with `git -C sys/stable-diffusion.cpp rebase --skip` (or drop it if it applied without a textual conflict).
   - **Check non-conflicting commits too**: Even if a local commit replays without conflicts, verify it was not semantically superseded or partially duplicated by upstream; drop or adapt it accordingly.
   - **Track dispositions**: Record for each original local commit whether it was **rebased** (kept as-is), **adapted** (what upstream covered, what additional local part was kept, and the adapted commit message), or **skipped** (what upstream change completely superseded it).
   - Continue until `git -C sys/stable-diffusion.cpp rebase` finishes cleanly.
4. Confirm the rebased commit history sits cleanly on top of `origin/master` and keep local `master` synced as a clean upstream mirror:
   ```powershell
   git -C sys/stable-diffusion.cpp log --oneline origin/master..HEAD
   git -C sys/stable-diffusion.cpp branch -f master origin/master
   ```

### Rebase the Nested `ggml` Submodule (`sys/stable-diffusion.cpp/ggml`)

5. Read the new pinned `ggml` commit from `sys/stable-diffusion.cpp`:
   ```powershell
   git -C sys/stable-diffusion.cpp rev-parse origin/master:ggml
   ```
   Save this as `<new_ggml>`.
6. If `<new_ggml>` differs from `<old_ggml>`:
   - Fetch upstream `ggml` commits (run outside the sandbox if network access is required):
     ```powershell
     git -C sys/stable-diffusion.cpp/ggml fetch origin
     ```
     *(If `<new_ggml>` is not fetched by default refspecs, also run `git -C sys/stable-diffusion.cpp/ggml fetch origin <new_ggml>`.)*
   - Rebase local `ggml` commits onto `<new_ggml>` using `--onto` so only local commits (`<old_ggml>..HEAD`) are replayed (never run `git submodule update`, which would discard or detach local commits, and never merge):
     ```powershell
     git -C sys/stable-diffusion.cpp/ggml rebase --onto <new_ggml> <old_ggml> HEAD
     ```
   - Apply the same **upstream precedence** rules as in step 3: keep upstream's change where it overlaps with a local `ggml` commit; if a local commit contains additional changes beyond upstream's fix, keep only the additional part and commit it with an adapted commit message (before `git -C sys/stable-diffusion.cpp/ggml rebase --continue`, or via amend/reword); if upstream completely supersedes a local commit, skip/drop it (`git -C sys/stable-diffusion.cpp/ggml rebase --skip` or drop if it replayed cleanly). Check non-conflicting commits for semantic overlap too, record each commit's **rebased / adapted / skipped** disposition, and continue until the rebase finishes cleanly.
   - Confirm the rebased `ggml` commit history sits cleanly on top of `<new_ggml>`:
     ```powershell
     git -C sys/stable-diffusion.cpp/ggml log --oneline <new_ggml>..HEAD
     ```
   - After `sys/stable-diffusion.cpp/ggml` (`fork`) is at its final rebased commit (or kept at its existing `fork` HEAD if `<new_ggml> == <old_ggml>`), ensure `sys/stable-diffusion.cpp/.gitmodules` points `ggml` to `https://github.com/eifert/ggml.git` and re-create the isolated tip commit on `sys/stable-diffusion.cpp`'s `fork` branch:
     ```powershell
     git -C sys/stable-diffusion.cpp add .gitmodules ggml
     git -C sys/stable-diffusion.cpp commit -m "chore(fork): point ggml submodule to eifert fork"
     ```

## 3. Audit Upstream Interface, Option Keys, and Wire Enums

Diff `<old_upstream>..origin/master` for both the public C headers consumed by `sys/wrapper.h` and the upstream option-key / wire-enum definitions (since `diffusion-rs` `0.2.0+` defines pure Rust wire enums in `src/api/types.rs` and string-keyed option setters in `src/api/config.rs` rather than binding `src/core/option_types.h`):

```powershell
git -C sys/stable-diffusion.cpp diff <old_upstream>..origin/master -- `
  include/stable-diffusion.h `
  src/core/option_types.h `
  src/core/option_types.cpp `
  src/api/options.cpp `
  docs/guides/c_api.md `
  CMakeLists.txt
```

If `<new_ggml>` differs from `<old_ggml>`, also diff `ggml` headers consumed by `sys/wrapper.h`:

```powershell
git -C sys/stable-diffusion.cpp/ggml diff <old_ggml>..<new_ggml> -- include/ggml-backend.h
```

Categorize every change into:
- **Breaking / modified interface changes**: removed or renamed C functions, changed signatures/callbacks, modified/removed `sd_type_t` variants, renamed/removed/DGL-only (`dgl_only_parameter()`) option keys in `src/api/options.cpp`, renamed/removed wire names or aliases in `src/core/option_types.cpp` / `src/api/options.cpp` (`SampleMethod`, `Scheduler`, `Prediction`, `RngFunction`, `LoraApplyMode`, `PreviewMode`, `VaeFormat`, `ControlType`, `HiresUpscaler`, `CacheConfig`), or CMake/build flag/library changes.
- **New public features**: newly added C functions in `include/stable-diffusion.h`, newly added `sd_opt_t` keys in `src/api/options.cpp`, or new wire-enum values (e.g., new samplers, schedulers, predictions, cache modes, control types, hires upscalers, or `sd_type_t` weight types).

## 4. Fix Breakages & Sync Enum / Option Drift

Update the Rust codebase to resolve any compilation, bindgen, CMake/linking, or runtime option-key breakages caused by upstream changes:

- `sys/wrapper.h` and `sys/build.rs` — bindgen header includes, CMake defines, or linked libraries.
- `src/api/types.rs` — sync `WEIGHT_TYPES` (`sd_type_t`) and any modified/removed wire-enum variants or aliases (`SampleMethod`, `Scheduler`, `Prediction`, `RngFunction`, `LoraApplyMode`, `PreviewMode`, `VaeFormat`, `ControlType`, `HiresUpscaler`, `CacheConfig`).
- `src/api/config.rs` — sync any renamed, removed, or newly DGL-only option keys on `ModelConfig`, `ImageConfig`, `VideoConfig`, and `UpscalerConfig`.
- `src/api/native.rs`, `src/api/context.rs`, `src/api/upscaler.rs`, `src/api/dgl.rs`, `src/api/mod.rs` — FFI calls, tensor/result wrappers, callbacks, and utilities.
- `src/modifier.rs`, `src/preset.rs`, `src/preset_builder.rs`, `cli/src/main.rs` — high-level preset/modifier/CLI code if affected.

Focus on fixing breakages (and keeping existing wire enums/option keys in sync with upstream) in this step. Leave exposing brand-new optional features, new option keys, and new enum variants for the proposal in Step 6 unless the user explicitly asks to implement them immediately.

## 5. Build and Verify (`--release --features hipblas`)

`diffusion-rs` **must** be built in release mode with the `hipblas` feature enabled:

```powershell
cargo build --release --features hipblas
```

Also verify the rest of the workspace and unit tests compile and pass (note: on Windows, initialize the VS Developer environment with `vcvars64.bat`, and run CMake/MSVC builds outside the sandbox if `mspdbsrv.exe` fails with `C1902` inside the sandbox):

```powershell
cargo build --workspace --release --features hipblas
cargo test --lib --release --features hipblas
```

Confirm that:
- `diffusion-rs-sys` bindgen generation succeeds without warnings about falling back to bundled bindings.
- CMake/Ninja builds `stable-diffusion.cpp` with hipBLAS cleanly.
- Rust compilation, linking, and all non-ignored unit tests (`enum_wire_name_round_trips`, `all_option_keys_accepted_by_cpp`, `dgl_and_system_utilities_work`, `loop_config_and_circular_pad_work`, `api::native::tests`) pass with zero errors.

## 6. Propose Rust Bindings for New Features

If upstream introduced any **new features** (`include/stable-diffusion.h` functions/callbacks, new `sd_opt_t` keys in `src/api/options.cpp`, or new wire-enum values in `src/core/option_types.cpp` / `src/api/options.cpp`), present a structured proposal to the user detailing how to expose each one in `diffusion-rs`:

For each new feature, include:
1. **Upstream C/C++ API**: exact function, `sd_opt_t` key, or wire-enum value/alias and its purpose.
2. **Proposed Rust Exposure**: concrete design across `src/api/{types,config,context,upscaler,dgl,native,mod}.rs` (and `src/modifier.rs` / `src/preset.rs` / `cli/src/main.rs` where relevant), including Rust types, `Option<...>` builder fields, serde representation, and `to_*_opt()` wiring.
3. **Notes / Trade-offs**: backwards compatibility, memory/lifetime handling, or interactions with existing options.

End by summarizing:
- The old and new `origin/master` commits in `sys/stable-diffusion.cpp`, and a breakdown of every local commit's disposition:
  - **Rebased** (kept as-is)
  - **Adapted** (what upstream covered, what additional local part was retained, and the adapted commit message)
  - **Skipped** (completely superseded by upstream, noting the superseding upstream change)
- When `ggml` was updated, the old and new pinned `ggml` commits (`<old_ggml>` -> `<new_ggml>`) and the same **rebased / adapted / skipped** breakdown for local commits in `sys/stable-diffusion.cpp/ggml`.
- Any Rust binding, enum, or option-key breakages fixed.
- The `--release --features hipblas` build and `cargo test --lib` results.
- The proposal for new public features, option keys, and enum variants, asking which ones the user wants implemented.

### Fork Gitlink & Bottom-Up Push

When committing the updated `sys/stable-diffusion.cpp` submodule pointer in `diffusion-rs` (`fork`), keep `.gitmodules` pointing `sys/stable-diffusion.cpp` to `https://github.com/eifert/stable-diffusion.cpp.git` in the isolated tip commit `chore(fork): point stable-diffusion.cpp submodule to eifert fork` (stage `.gitmodules` and `sys/stable-diffusion.cpp` together).

When the user asks to push to GitHub, always push bottom-up with `--force-with-lease` so referenced submodule commits exist on GitHub before parents point to them:

```powershell
git -C sys/stable-diffusion.cpp/ggml push --force-with-lease eifert fork
git -C sys/stable-diffusion.cpp push --force-with-lease eifert fork
git push --force-with-lease eifert fork
```
