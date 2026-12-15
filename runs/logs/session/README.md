# Session logs

Written while the results in this repository were produced (2026-12-15, times in UTC), by the shell scripts that
chained the stages and by a memory monitor. They are the record behind the incidents described in
`projects/3_experiment_tool/README.md`.

- `p1_chain.log`: the stages of Project 1 in the order they ran, with exit codes. The scorecard was started at
  04:41:24, stopped at 04:59:04 (exit 143) and restarted from the cache at 04:59:47.
- `p2_chain.log`: the stages of Project 2 in the order they ran. The machine was restarted while the exploratory
  sweep was running; the chain resumed at 12:23:02.
- `mem_guard.log`: the memory monitor. Its first version (lines "new low") logged the machine's available memory;
  the later version (lines "new high") logs the memory the session's processes hold against their shared limit of
  13,674 MiB, and stops the lower-priority Project 1 job when that passes a ceiling (one such event, at 04:59:04).
