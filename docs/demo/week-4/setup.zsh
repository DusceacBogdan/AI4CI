# Hidden setup of the recording: settings from .env, a scratch folder and four short names.
setopt interactivecomments nomonitor nopromptsp
source .venv/bin/activate
set -a; . ./.env; set +a
export PS1='$ ' REDIS=redis://localhost:6379/14 OUT=$(mktemp -d /tmp/demo.XXXX)

# sql QUERY: run it as app_role, the role of the online services
sql() { docker compose exec -T timescaledb psql -U app_role -d "$POSTGRES_DB" -P footer=off -c "$1" }

# publish STREAM EVENT: add one event to the run demo-a
publish() { docker compose exec -T redis redis-cli -n 14 XADD $1 '*' run_id demo-a event "$2" }

# windows RUN PLC [TIME...]: some features of its stored windows
windows() {
  local times="${(j:,:)${(qq)@[3,-1]}}"
  sql "SELECT to_char(window_start, 'HH24:MI:SS') AS window, (features->>'reads')::int AS reads,
       (features->>'registers')::int AS registers, (features->>'unknown_source_commands')::int AS unknown_source,
       (features->>'sp_dosing_rate_sp')::int AS dosing_setpoint,
       round((features->>'chlorine_mg_l_mean')::numeric, 2) AS chlorine
       FROM window_features WHERE run_id = '$1' AND plc_id = '$2'
       ${times:+AND to_char(window_start, 'HH24:MI:SS') IN ($times)} ORDER BY 1"
}

# remove what the recording stored; app_role cannot delete, so this uses the admin role
cleanup() {
  for table in telemetry_raw modbus_raw window_features quarantine; do
    docker compose exec -T timescaledb psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "DELETE FROM $table WHERE run_id LIKE 'demo-%'"
  done
  docker compose exec -T redis redis-cli -n 14 DEL telemetry.raw modbus.raw >/dev/null
  rm -rf "$OUT"
}
