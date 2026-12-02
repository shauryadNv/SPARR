# SwiftStack (PDX) data upload — context for a new thread

Written 2026-11-12 from the earlier Claude Code session log. Start a new thread with:
"Read ~/SPARR/notes/swiftstack_upload_context.md and continue from there."

## Rules
- Never print or copy the keys in `~/.config/rclone.conf`.
- Don't upload, delete or overwrite anything on the cluster without asking first.
- Read-only checks (`lsf`, `size`, `check`, small `cat --count` reads) are fine.

## Setup
- rclone v1.75.2 is at `~/.local/bin/rclone` (installed 2026-10-09, checksum verified).
- Config: `~/.config/rclone.conf`. This is **not** rclone's default path, so always pass `--config ~/.config/rclone.conf` or `export RCLONE_CONFIG=~/.config/rclone.conf`.
- Remote `pbss-shauryad-s3`: type s3, provider AWS, endpoint `https://pdx.s8k.io`, region us-east-1. The key belongs to the `team-isaac` account.
- Destination: `pbss-shauryad-s3:datasets/shauryad/sparr_data/`. The same location over Swift is `https://pdx.s8k.io/v1/AUTH_team-isaac/datasets/shauryad/sparr_data/`.

## What was uploaded (2026-10-09)
- Source: `~/workspaces/sparr/data/exps`. **That folder no longer exists locally**; the repo moved to `~/SPARR` (`~/SPARR/data` is now about 1.1 TB).
- Contents: 399 files, 1.174 TiB (179 session `.h5` files, plus demos `.pkl` and Phase 2 learner files). Two `*.partial.h5` files were excluded.
- Command used:
  `rclone copy data/exps pbss-shauryad-s3:datasets/shauryad/sparr_data --exclude "*.partial.h5" --transfers 8 --checkers 16 --s3-chunk-size 64M --s3-upload-concurrency 4`
- Verified with `rclone check --one-way` (full checksums): all 399 files matched, 0 differences. Logs: `~/sparr_data_upload.log`, `~/sparr_data_verify.log`, `~/sparr_data_verify_result.txt`.
- `README.md` was uploaded next to the data (byte-identical to the old `data/exps/README.md`). It covers:
  - the layout and folder-name tokens;
  - every HDF5 field;
  - the label values found in all 7,344 trials;
  - the demos pickle format;
  - caveats.
- Data collected after 2026-10-09 (everything new in `~/SPARR/data`: phase1, runs, eval, replay, ...) has **not** been uploaded.

## Open issue: colleague gets 409 on large files (reported 2026-10-22)
- Small files (README) open fine. Every `.h5` and `.pkl` returns **409**, and the `datasets+segments` container returns **401**.
- Cause: large files uploaded through S3 are stored as segmented objects. `datasets` holds only a manifest; the pieces live in the hidden container `datasets+segments` under `AUTH_team-isaac`. Read access is checked per container, and the colleague can't read the segments container.
- This can't be fixed from our S3 key: S3 rejects `datasets+segments` as a bucket name, and Swift ACLs are per container. An `AUTH_team-isaac` admin has to fix it:
  - `swift stat datasets` (read its `Read ACL`)
  - `swift post -r '<same value>' 'datasets+segments'`
  - Caveat: this exposes the pieces of every large file in `datasets`, not just ours.
  - Alternative: give the colleague an S3 key for team-isaac.
- Verified 2026-10-22 with our key: all 400 objects are listed. 1 MiB reads at the start, middle and end of the largest `.h5` (57.7 GiB) and of `demos_1_5mm_noise_10mm_start.pkl` (1.1 GiB) all succeed, so the data is intact.
- **Status unknown:** we don't know whether the admin applied the ACL change. Next step: ask the colleague to retry one `.h5`.

## Likely next tasks
- Upload newer data from `~/SPARR/data`: decide which folders, a destination prefix, and whether to exclude `*.partial.h5`. Dry-run first with `rclone copy --dry-run` / `rclone size`.
- Update the remote README for the new data.
