# Week 4 demo: attacks, ingestion and windows on the live stack.
# Run from the repository root, with the Docker services up: vhs docs/demo/week-4/ingestion.tape

Output docs/demo/week-4/ingestion.gif
Output docs/demo/week-4/ingestion.mp4

Set Shell zsh
Set FontSize 15
Set Width 1400
Set Height 820
Set Padding 20
Set Theme "Builtin Dark"
Set TypingSpeed 20ms
Set WaitTimeout 45s

Hide
Type "source docs/demo/week-4/setup.zsh && clear"
Enter
Sleep 1s
Show

Type "# 1. All tests, in three parts side by side"
Enter
Type "pytest -q tests/test_attacks.py > $OUT/attacks.log &"
Enter
Type "pytest -q --ignore=tests/test_attacks.py --ignore=tests/test_ingestion.py > $OUT/others.log &"
Enter
Type "pytest tests/test_ingestion.py -v --no-header | grep -v poison_entries_get | cut -c1-120; wait; tail -qn 1 $OUT/*.log; echo done"
Enter
Wait+Screen /(?m)^done/
Sleep 1s
Screenshot docs/demo/week-4/01-tests.png
Sleep 2s

Type "clear"
Enter
Type "# 2. Three hours with four attacks, stored while they are published"
Enter
Type "python -m ingestion --redis $REDIS & ING=$!"
Enter
Sleep 1s
Type "python -m simulator --scenario configs/scenarios/attacks.yaml --seed 44 --duration 3h --redis $REDIS --speed 0 --run-id demo-a --out $OUT/a"
Enter
Wait+Screen /run demo-a: [0-9]+/
Sleep 1s
Type "kill $ING; wait $ING"
Enter
Wait+Screen /largest lag/
Sleep 1s
Type "# the drain closes the last windows"
Enter
Type "python -m ingestion --redis $REDIS --drain"
Enter
Wait+Screen /(?s)largest lag.*largest lag/
Type "# unique events in the simulator's files, and stored events"
Enter
Type "for f in telemetry modbus; do echo $f $(sort -u $OUT/a/$f.jsonl | wc -l); done"
Enter
Sleep 1s
Type `sql "SELECT (SELECT count(*) FROM telemetry_raw WHERE run_id = 'demo-a') AS telemetry, (SELECT count(*) FROM modbus_raw WHERE run_id = 'demo-a') AS modbus"`
Enter
Sleep 2s
Screenshot docs/demo/week-4/02-live-ingestion.png
Sleep 2s

Type "clear"
Enter
Type "# 3. The attacks that were injected, and what the 30 s windows show"
Enter
Type `jq -r '[.attack_type, .target_plc, .start_ts[11:19], .end_ts[11:19]] | @tsv' $OUT/a/attacks.jsonl | column -t`
Enter
Sleep 1s
Type "# PLC-2: normal, flood, normal, spoofing (setpoint up, chlorine not), normal, malicious setpoint, normal"
Enter
Type "windows demo-a PLC-2 08:10:00 08:14:30 08:36:00 08:45:00 09:15:00 09:25:00 09:40:00"
Enter
Sleep 2s
Type "# PLC-1: normal, then reconnaissance over 50 registers"
Enter
Type "windows demo-a PLC-1 10:30:00 10:32:30"
Enter
Sleep 2s
Screenshot docs/demo/week-4/03-attacks-in-windows.png
Sleep 3s

Type "clear"
Enter
Type "# 4. The same run again, with ingestion killed in the middle"
Enter
Type "python -m ingestion --redis $REDIS & ING=$!"
Enter
Sleep 1s
Type "python -m simulator --scenario configs/scenarios/attacks.yaml --seed 44 --duration 3h --redis $REDIS --speed 0 --run-id demo-b & SIM=$!"
Enter
Sleep 2s
Type "kill -9 $ING; wait $SIM"
Enter
Wait+Screen /run demo-b: [0-9]+/
Type `sql "SELECT count(*) AS windows_before_restart FROM window_features WHERE run_id = 'demo-b'"`
Enter
Sleep 1s
Type "python -m ingestion --redis $REDIS --drain"
Enter
Wait+Screen /largest lag/
Type "# windows that differ from the run without a kill"
Enter
Type `sql "SELECT count(*) AS different FROM (SELECT window_start, plc_id, features FROM window_features WHERE run_id = 'demo-a' EXCEPT SELECT window_start, plc_id, features FROM window_features WHERE run_id = 'demo-b') d"`
Enter
Sleep 2s
Screenshot docs/demo/week-4/04-kill-and-restart.png
Sleep 2s

Type "clear"
Enter
Type "# 5. Bad input: broken JSON, a reused id with a malicious write, a wrong clock, a wrong type"
Enter
Type "EV=$(tail -n 1 $OUT/a/modbus.jsonl); echo $EV"
Enter
Type "publish modbus.raw '{broken'"
Enter
Sleep 500ms
Type `publish modbus.raw "$(jq -c '.function_code=6 | .register=40012 | .value=200' <<< $EV)"`
Enter
Sleep 500ms
Type `publish modbus.raw "$(jq -c '.txn_id="x1" | .ts="2026-12-01T15:30:00Z"' <<< $EV)"`
Enter
Sleep 500ms
Type `publish telemetry.raw "$(tail -n 1 $OUT/a/telemetry.jsonl | jq -c '.seq="55"')"`
Enter
Sleep 500ms
Type "python -m ingestion --redis $REDIS --drain"
Enter
Wait+Screen /largest lag/
Type `sql "SELECT stream, reason FROM quarantine WHERE run_id = 'demo-a' ORDER BY id"`
Enter
Sleep 2s
Screenshot docs/demo/week-4/05-quarantine.png
Sleep 3s

Type "clear"
Enter
Type "# 6. Late events: delays up to 20 s, but windows wait only 5 s"
Enter
Type "echo 'imperfections: {jitter_s: 20}' > $OUT/late.yaml"
Enter
Type "python -m simulator --scenario $OUT/late.yaml --seed 44 --duration 30m --redis $REDIS --speed 0 --run-id demo-late"
Enter
Wait+Screen /run demo-late: [0-9]+/
Type "python -m ingestion --redis $REDIS --drain"
Enter
Wait+Screen /largest lag/
Type `sql "SELECT is_late, count(*) AS modbus_events FROM modbus_raw WHERE run_id = 'demo-late' GROUP BY 1 ORDER BY 1"`
Enter
Sleep 2s
Screenshot docs/demo/week-4/06-late-events.png
Sleep 2s

Type "clear"
Enter
Type "# 7. A command flood from 10.0.1.99 at 20x speed, blocked through the control API"
Enter
Type "echo 'attacks: [{type: command_flood, start: 1m, duration: 2m, src_ip: 10.0.1.99, target: PLC-2}]' > $OUT/flood.yaml"
Enter
Type "python -m ingestion --redis $REDIS & ING=$!"
Enter
Sleep 1s
Type "python -m simulator --scenario $OUT/flood.yaml --seed 44 --duration 5m --redis $REDIS --speed 20 --control-port 8010 --run-id demo-flood & SIM=$!"
Enter
Sleep 2s
Type `curl -s -X POST localhost:8010/actions/block_source -H 'Content-Type: application/json' -d '{"src_ip": "10.0.1.99"}'; echo`
Enter
Wait+Screen /blocked_sources/
Type "wait $SIM; sleep 1; kill $ING; wait $ING"
Enter
Wait+Screen /largest lag/
Type "windows demo-flood PLC-2"
Enter
Sleep 2s
Screenshot docs/demo/week-4/07-block-source.png
Sleep 3s

Type "clear"
Enter
Type "# 8. The online role cannot read the labels"
Enter
Type `sql "SELECT current_user"`
Enter
Sleep 1s
Type `sql "SELECT * FROM ground_truth.attack_registry"`
Enter
Sleep 2s
Screenshot docs/demo/week-4/08-labels-protected.png
Sleep 2s

Hide
Type "cleanup"
Enter
Sleep 4s
