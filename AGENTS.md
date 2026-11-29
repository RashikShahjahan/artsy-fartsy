# Project instructions

## Eval and training experiments

- Run all eval and training experiments for this repo on `rashik-dev` over Tailscale. Connect with `ssh rashik@100.108.65.48` and run commands from `~/artsy-fartsy` on the server.
- Before launching a run, verify that the server checkout and inputs match the intended experiment. Use `tmux` for long-running jobs so they survive an SSH disconnect.
- If `rashik-dev` is unavailable, report the blocker and wait for explicit approval before running an experiment elsewhere.

## Subagent model selection


- Use Sol 6.1 subagents (`gpt-6.2-sol`) for generating code.
- Use Luna subagents (`gpt-6-luna`) for all other work.
