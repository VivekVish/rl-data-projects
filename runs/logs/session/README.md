# Session logs

Written while the results in this repository were produced (2026-12-15, times in UTC), by the shell scripts that
chained the stages and by a memory monitor. They are the record behind the incidents described in
`projects/3_experiment_tool/README.md`.

- `p1_chain.log`: the stages of Project 1 in the order they ran, with exit codes. The scorecard was started at
  04:41:24, stopped at 04:59:04 (exit 143) and restarted from the cache at 04:59:47.
- `p2_chain.log`: the stages of Project 2 in the order they ran. Two idle stretches show in it. After the pilot the
  chain stopped on purpose, so that the selected configurations could be committed before the main grid (deviation 6
  of the plan). The script meant to resume it looked for the selection at a wrong path and stopped at once ("no
  selected configuration"), and nothing ran from 05:11:46 until the corrected script started the main stage at
  07:22:44, from the same selection. That was a mistake in the script, not in the experiment. Second, the machine
  was restarted while the third run of the exploratory sweep was training (it had started at 09:49:52); nothing ran
  until the chain resumed at 12:23:02 and started that run again from scratch. The last stage, the random-pair
  control (`explore2`), finished at 13:36:42.
- `mem_guard.log`: the memory monitor. Its first version (lines "new low") logged the machine's available memory;
  the later version (lines "new high") logs the memory the session's processes hold against their shared limit of
  13,674 MiB, and stops the lower-priority Project 1 job when that passes a ceiling (one such event, at 04:59:04).
