# Week 2 demo: Simulator v1 tests and CLI.
# Run from the repository root: vhs docs/demo/week-2/simulator.tape

Output docs/demo/week-2/simulator.gif
Output docs/demo/week-2/simulator.mp4

Set Shell zsh
Set FontSize 15
Set Width 1400
Set Height 820
Set Padding 20
Set Theme "Builtin Dark"
Set TypingSpeed 25ms

Hide
Type "setopt interactivecomments && source .venv/bin/activate && export PS1='$ ' && export OUT=$(mktemp -d) && clear"
Enter
Show

Type "# 1. Unit tests for the simulator"
Enter
Type "pytest tests/test_simulator.py -v --no-header | cut -c1-110"
Enter
Sleep 7s
Screenshot docs/demo/week-2/01-simulator-tests.png
Sleep 1s

Type "clear && pytest -q"
Enter
Sleep 7s
Screenshot docs/demo/week-2/02-full-suite.png
Sleep 1s

Type "clear"
Enter
Type "# 2. Simulate one day with seed 7"
Enter
Type "python -m simulator --config configs/plant.yaml --seed 7 --duration 1d --out $OUT/a"
Enter
Sleep 6s
Type "(cd $OUT/a && wc -l *.jsonl)"
Enter
Sleep 1s
Type "head -n 3 $OUT/a/telemetry.jsonl | jq -c 'with_entries(select(.value != null)) | del(.schema_version)'"
Enter
Sleep 1s
Type "jq -c 'select(.function_code != 3) | del(.schema_version)' $OUT/a/modbus.jsonl | head -n 4"
Enter
Sleep 3s
Screenshot docs/demo/week-2/03-one-day-run.png
Sleep 1s

Type "clear"
Enter
Type "# 3. Same seed gives identical files, another seed differs"
Enter
Type "python -m simulator --config configs/plant.yaml --seed 7 --duration 1d --out $OUT/b"
Enter
Sleep 6s
Type "python -m simulator --config configs/plant.yaml --seed 8 --duration 1d --out $OUT/c"
Enter
Sleep 6s
Type "shasum $OUT/{a,b,c}/telemetry.jsonl | sed 's|/.*/||'"
Enter
Sleep 3s
Screenshot docs/demo/week-2/04-determinism.png
Sleep 1s

Type "clear"
Enter
Type "# 4. A bad config gives a one-line error"
Enter
Type "python -m simulator --config missing.yaml --seed 1 --duration 1h --out $OUT/x; echo exit=$?"
Enter
Sleep 2s
Type "python -m simulator --config configs/plant.yaml --seed 1 --duration 2x --out $OUT/x; echo exit=$?"
Enter
Sleep 3s
Screenshot docs/demo/week-2/05-config-errors.png
Sleep 1s

Type "clear"
Enter
Type "# 5. Publish 10 minutes to Redis Streams (db 15) and count entries"
Enter
Type "python -m simulator --config configs/plant.yaml --seed 7 --duration 10m --out $OUT/r --redis redis://localhost:6379/15 --speed 0"
Enter
Sleep 4s
Type "(cd $OUT/r && wc -l *.jsonl | head -2)"
Enter
Sleep 1s
Type "for s in telemetry.raw modbus.raw; do echo $s $(docker compose exec -T redis redis-cli -n 15 XLEN $s); done"
Enter
Sleep 3s
Screenshot docs/demo/week-2/06-redis-streams.png
Sleep 1s

Hide
Type "docker compose exec -T redis redis-cli -n 15 DEL telemetry.raw modbus.raw >/dev/null; rm -rf $OUT"
Enter
Sleep 2s
