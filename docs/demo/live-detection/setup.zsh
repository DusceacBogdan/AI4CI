# Hidden setup of the recording: settings from .env, a scratch folder and a few short names.
setopt interactivecomments nomonitor nopromptsp
source .venv/bin/activate
set -a; . ./.env; set +a
export PS1='$ ' REDIS=redis://localhost:6379/14 OUT=$(mktemp -d /tmp/demo.XXXX) OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1

admin() { docker compose exec -T timescaledb psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -P footer=off -c "$1" }

# compare RUN: the incidents of the trigger next to the true attacks. Only the admin and the ETL role can read those
compare() {
  admin "SELECT to_char(i.opened_at, 'HH24:MI:SS') AS opened, to_char(i.closed_at, 'HH24:MI:SS') AS closed, i.plc_id AS plc,
           array_to_string(i.inputs, ', ') AS fired, coalesce(a.attack_type, '- false alarm') AS true_attack,
           to_char(a.start_ts, 'HH24:MI:SS') AS attack_start
         FROM incidents i LEFT JOIN ground_truth.attack_registry a ON a.run_id = i.run_id AND a.target_plc = i.plc_id
           AND a.start_ts < i.closed_at AND a.end_ts > i.opened_at
         WHERE i.run_id = '$1' ORDER BY i.opened_at"
}

# silence RUN: how many windows the trigger checked without the models, and why
silence() {
  admin "SELECT count(*) AS windows, coalesce(problem, 'the models answered') AS models
         FROM trigger_windows WHERE run_id = '$1' GROUP BY 2 ORDER BY 1 DESC"
}

# remove what the recording stored
cleanup() {
  kill $MODELS $ING $TRG 2>/dev/null
  for table in alerts incidents trigger_windows window_features telemetry_raw modbus_raw quarantine ground_truth.attack_registry; do
    admin "DELETE FROM $table WHERE run_id LIKE 'demo-%'"
  done
  docker compose exec -T redis redis-cli -n 14 DEL telemetry.raw modbus.raw >/dev/null
  rm -rf "$OUT"
}
