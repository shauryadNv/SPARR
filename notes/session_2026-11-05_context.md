# Session context: Nov 3–5, 2026 (Claude Code session 2b3f7d26)

Saved 2026-12-01 when the session was closed. Everything below is uncommitted in `~/SPARR` unless stated.
Resume the original thread (if still on disk): `cd ~/workspaces/sparr && claude --resume 2b3f7d26-8e6a-419e-88f1-7f50a4e59ef1`.

## 1. Showcase / eval live viewer (`docker/phase2/container/showcase-view.py`, `docker/phase2/session.sh`)
- Success-rate text removed from the display.
- Window opens normally (Qt `WINDOW_NORMAL|KEEPRATIO|GUI_NORMAL`); drag/snap it to half of the 4K TV, picture scales with it.
  The old "tiny picture" bug: `cv2.getWindowImageRect` returns the last image size, so frames shrank every tick.
- Options: `--tall` (half-screen layout), `--position X,Y`, `--fullscreen`; keys `t` tall/wide, `f` fullscreen, `q`/Esc quit. `--region` was removed.
- Command: `DISPLAY=:0 ./docker/phase2/session.sh showcase-view --tall` (DP-5 TV is at +2560,0 on :0; :1 hangs).
- `session.sh` now passes `ROS_DOMAIN_ID` on every `docker exec` (fixes clash with a foreign driver on domain 221;
  set `export SPARR_ROS_DOMAIN_ID=42` in all windows).

## 2. Finger CAD (`~/SPARR/hardware/`)
- `make_ratchet_fingers.py` -> `custom_fingers_ratchet.*`: sawtooth grooves (0.6 mm deep, 1.5 mm pitch) on the green pad
  face (12, y=+6.65) and yellow pocket floor (7, y=-6.45); flat steps face up so the overmold can ride up but not slide down.
  Renders: `ratchet_renders/`.
- `make_raised_wall_fingers.py` (user's preferred fix) -> `custom_fingers_raised_wall.*`: yellow cradle side-wall tops
  (both walls, band y -6.5..8 mm beside the plug) lifted by `RAISE = 1.5 mm` so the plug's L-part rests on them and the
  plug can't drop (~2.1 mm drop measured in wrist cams). Cut at z=18, lift, fill with prism (avoids an OCCT fuse bug).
  Checked: valid solids, no overlap with closed green finger or with the plug body over its 2.1 mm travel.
  `custom_fingers_ratchet_raised_wall.*` = both changes. Green finger unchanged. Renders: `raised_wall_renders/`.
- Plug reference: workspaces/isaac commit 6f9d3e670f (straight plug, housing extended 13.3 mm to seat on the upper ledge);
  plug->STEP transform: rot diag(1,-1,-1), translation (102.5, 0.85, 26.85) mm. Sim plug has no L-boot, so the 1.5 mm is
  from the camera-measured drop. **Before printing: measure the L-part-to-wall-top gap with the plug pushed fully up.**

## 3. Nov 4 eval failure analysis (checkpoint `1_5mm_noise_10mm_off_bg_const_socket_noise_aug/actor_params_step20000`)
File: `data/eval/.../actor_params_step20000/sparr_phase1_20261104T230533_078028Z.h5`: 294 scored, 167 success (57%),
110 timeout, 17 runaway.
- Not mainly grasp slip: plug ~2 mm up/down slip happens equally in successes (lower-start trials actually failed less).
- Failure pattern: plug lands ~2.3 mm off the hole, stalls on the socket face ~8.5 mm above seated pressing ~17 N,
  then walks off in -y (residual pushes -y steadily). Failures cluster (P(fail|fail)=0.54 vs 0.35).
- Bigger factors: (1) start pose was re-taught 11 mm low (z 0.3350 vs 0.3463 in training);
  (2) physical change Nov 3 -> Nov 4: seated position moved ~0.6 mm in -y and seating force roughly doubled
  (socket fixture/calibration suspected). Nov 3 evals were 85–91%.

## 4. Correct taught reset (start) pose for this checkpoint
Flange pose in world: xyz = (0.4748, 0.1292, **0.3463**) m, quat xyzw = (0.70422, 0.70997, 0.00442, 0.00052),
rpy (extrinsic xyz) = (179.60, -0.31, 90.47) deg. Used by all its training sessions, the base_stochastic_exps_bg_const
demos, Nov 3 evals and showcases. Wrong pose in recent evals: (0.4749, 0.1298, 0.3350), quat (0.70237, 0.71179, 0.00525, 0.00052)
(old Oct 15–27 pose). Set by jogging there and `./docker/phase2/session.sh teach` (not during a trial).
`region_curr` run used yet another pose (z 0.3447, yaw 88.7 deg).

## 5. Other findings / open items
- Base policy mean bang-bangs: sign flips on 60–90% of steps in dx/dy/rx/ry (±3–6 normalized, hidden by the ±1 clip);
  also in Phase 1 data. Likely the base LSTM at 15 Hz vs 30 Hz trained (preflight warns). Not investigated.
- Machine: on Nov 5, unattended-upgrade moved the NVIDIA driver 595.91.07 -> 595.99.02, causing
  "Driver/library version mismatch" and missing `/run/nvidia-persistenced/socket` (containers failed). Fix was a reboot
  (machine now on kernel 7.0.0-42). Suggested blocking NVIDIA packages from unattended-upgrade
  (`/etc/apt/apt.conf.d/51-no-nvidia-auto`); not applied as of 2026-12-01.
- `cont_curr` training was stopped at learner step 31359; checkpoint in `data/runs/1_5mm_noise_10mm_off_bg_const_cont_curr`.
- Offered, not done: report in `data/replay/analysis/`, plug-shift augmentation, non-latching curriculum gate,
  `--position` for the `watch` viewer.
- Constraints the user set: don't commit/push unless asked; never print keys from `~/.config/rclone.conf`;
  don't drive the user's tmux windows (read-only capture is fine); run analysis in docker `sparr-phase2:latest` with `--network none`.
