# 001: Development environment and keeping the host Mac clean

Status: accepted (2026-12-11)
Date: 2026-12-11

The "architecture seam" record (how much runs in Python and how much in Polymake) moves to
002, because it depends on this record and on 000.

## Context

- Host: Apple M5 (arm64), 16 GB RAM, macOS 27. Docker 29.9 is installed. Julia and Polymake are not.
  The system Python is 3.15, while the project targets 3.12.
- polymake.org states that the current Polymake release cannot be compiled or installed on recent
  macOS (Tahoe, which is macOS 26). This Mac runs macOS 27, so a native Homebrew build of Polymake
  is likely to fail or to need workarounds.
- Prebuilt Polymake binaries (polymake_jll, built for OSCAR) exist for aarch64 macOS and for
  aarch64 and x86_64 Linux.
- Requirement: keep the host machine clean. That means no system-wide installs that are hard to
  undo, no third-party code running with broad access to home-directory files, and nothing that
  could break the OS toolchain.
- Decision 000 (if accepted) adds several external tools (TropicalNN.jl/OSCAR, SplineCam, AffineLens,
  parx, SyReNN, an MILP solver), each with its own dependencies. Running their code also means
  running third-party code.

## Options

| # | Option | Summary |
|---|---|---|
| 1 | Native on the host | Homebrew Polymake and gmp, juliaup, a uv venv; everything runs on macOS |
| 2 | Host with project-local runtimes | uv venv plus juliapkg-managed Julia and polymake_jll, with `JULIA_DEPOT_PATH` inside the repo; no Homebrew |
| 3 | Docker dev container (Linux arm64), hardened | Python, Julia, OSCAR/Polymake and all adapters in one image; the Mac only holds the repo and Docker |
| 4 | Full Linux VM (Lima, UTM) | Same as 3 but a whole VM |
| 5 | Remote only (CI or a cloud box) | Nothing runs locally |

## Comparison

| Criterion | 1 Native | 2 Project-local | 3 Container | 4 VM | 5 Remote |
|---|---|---|---|---|---|
| Host stays clean | Poor (global brew installs) | Good | Very good | Very good | Best |
| Third-party code kept away from home directory | No | No | Yes (only the repo is mounted) | Yes | Yes |
| Works on macOS 27 today | Doubtful (Polymake build) | Probably, not verified | Yes (Linux arm64 binaries) | Yes | Yes |
| Same environment as CI | No | No | Yes (same image) | Partly | Yes |
| Reproducible for strangers | Poor | Fair | Very good (pinned image) | Fair | Fair |
| Speed of the edit, test loop | Fastest | Fast | Fast (bind mount, native arm64) | Slower | Slow |
| Setup effort | Medium, fragile | Medium | Medium, once | High | Medium |
| Undo | Hard | Delete the folder | `docker rm`, `docker image rm` | Delete the VM | Nothing to undo |

What comparable projects do: OSCAR and Polymake both document Linux as their primary platform and
publish Linux binaries. Container-based research environments (VS Code dev containers, Docker images
in JOSS submissions) are the usual way to make a mixed Python and Julia stack reproducible.
(To verify in P0: whether OSCAR publishes an official image we can pin, rather than building our own.)

## Recommendation

**Option 3: a hardened Docker dev container, Linux arm64, used for everything.**

Hardening, all in the compose or devcontainer config:
- Runs as a non-root user, with `no-new-privileges` and all Linux capabilities dropped.
- Only the repo folder is bind-mounted. No mount of the home directory, `~/.ssh`, `~/.aws` or the
  Docker socket. No `--privileged`.
- Resource caps: 4 CPUs and 6 GB of RAM (the Docker VM on this machine has about 7.7 GB). Exact enumeration can blow up, and a cap stops a runaway
  job from freezing the Mac.
- The base image is pinned by digest, Python packages by `uv.lock`, and Julia packages by
  `juliapkg.json` with a committed Manifest inside the image build.
- Network access only while the image builds. Experiment runs can use `--network none`, which also
  proves they need no downloads.
- CI builds the same image (GitHub Actions, Linux) and runs the tests inside it.

Host side: Docker and an editor only. Nothing from Homebrew, no Julia on macOS, no system Python
packages. Removing the whole project means deleting the folder and its image.

Fallback: if the arm64 image cannot get one dependency (an adapter that only ships x86_64), build
that service as a separate amd64 container under emulation. It is slower but still isolated.

## Consequences

- The Python to Julia seam (decision 002) can use juliacall inside one container, because Python
  and Julia share the same Linux userland. The macOS arm64 Polymake.jl risk goes away.
- Plots are written to files in the repo (PNG, SVG, HTML from plotly) and viewed on the Mac.
  No GUI inside the container.
- First image build takes a while because of the OSCAR and PyTorch downloads. Later builds are cached.
- The 6 GB memory cap sets a hard ceiling on network size. That ceiling becomes a reported
  tractability limit, which plan section 13 already treats as a finding.
- New files once approved: `Dockerfile` (or `.devcontainer/`), `compose.yaml`, and a `Makefile` with
  `make shell`, `make test` and `make clean-env`.
