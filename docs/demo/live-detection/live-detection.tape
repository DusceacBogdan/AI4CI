# Demo of live detection: simulator, ingestion, model server and trigger on the live stack.
# Run from the repository root, with the Docker services up and the champions registered:
#   vhs docs/demo/live-detection/live-detection.tape

Output docs/demo/live-detection/live-detection.gif
Output docs/demo/live-detection/live-detection.mp4

Set Shell zsh
Set FontSize 15
Set Width 1400
Set Height 820
Set Padding 20
Set Theme "Builtin Dark"
Set TypingSpeed 20ms
Set WaitTimeout 150s

Hide
Type "source docs/demo/live-detection/setup.zsh && clear"
Enter
Sleep 1s
Show

Type "# 1. The tests of the trigger, with Redis and TimescaleDB"
Enter
Type "pytest -q --no-header -W ignore tests/test_trigger.py; echo done"
Enter
Wait+Screen /(?m)^done/
Sleep 1s
Screenshot docs/demo/live-detection/01-tests.png
Sleep 1s

Type "clear"
Enter
Type "# 2. A simulated day with four attacks, 1000 times faster than real time"
Enter
Type "python -m models & MODELS=$!                       # the model server, with the champions of the registry"
Enter
Wait+Screen /model server on/
Type "curl -s localhost:8020/models; echo"
Enter
Sleep 1s
Type "python -m ingestion --redis $REDIS & ING=$!        # events to 30 s windows"
Enter
Type "python -m ingestion.trigger & TRG=$!               # windows to alerts and incidents"
Enter
Sleep 1s
Type "python -m simulator --scenario configs/scenarios/attacks.yaml --seed 41 --redis $REDIS --speed 1000 --registry --run-id demo-day"
Enter
Wait+Screen /labels in the attack registry/
Sleep 2s
Screenshot docs/demo/live-detection/02-live-day.png
Sleep 3s

Type "clear"
Enter
Type "# 3. The incidents next to the true attacks, which the trigger never sees"
Enter
Type "compare demo-day"
Enter
Wait+Screen /command_flood/
Sleep 1s
Type "# M3 names the attacks, and calls the three false alarms normal"
Enter
Type "python docs/demo/live-detection/classify.py demo-day"
Enter
Wait+Screen /command_flood \(/
Sleep 1s
Screenshot docs/demo/live-detection/03-incidents-and-attacks.png
Sleep 5s

Type "clear"
Enter
Type "# 4. The models are gone, and two floods come from the address of the operator station"
Enter
Type "kill $MODELS; wait $MODELS"
Enter
Sleep 1s
Type "python -m simulator --scenario configs/scenarios/repeated_flood.yaml --seed 47 --redis $REDIS --speed 600 --registry --run-id demo-silent"
Enter
Wait+Screen /labels in the attack registry/
Sleep 2s
Type "compare demo-silent"
Enter
Sleep 2s
Type "# the rules found both, and the trigger says that it worked without the models"
Enter
Type "silence demo-silent"
Enter
Sleep 2s
Type "kill $TRG; wait $TRG"
Enter
Wait+Screen /windows checked/
Sleep 1s
Screenshot docs/demo/live-detection/04-without-models.png
Sleep 4s

Hide
Type "clear; cleanup; echo cleaned"
Enter
Wait+Screen /(?m)^cleaned/
