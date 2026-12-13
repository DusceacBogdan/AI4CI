#!/bin/bash
# Creates the two application roles with passwords from the environment.
# app_role: online services, no access to ground truth.
# etl_role: offline ETL and evaluation, can read ground truth.
set -euo pipefail

psql -v ON_ERROR_STOP=1 \
     --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v app_pw="$APP_DB_PASSWORD" -v etl_pw="$ETL_DB_PASSWORD" <<'SQL'
CREATE ROLE app_role LOGIN PASSWORD :'app_pw';
CREATE ROLE etl_role LOGIN PASSWORD :'etl_pw';

GRANT USAGE ON SCHEMA public TO app_role, etl_role;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO app_role;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO app_role;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO etl_role;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO etl_role;

-- Only the ETL role may touch ground truth. app_role gets nothing here.
REVOKE ALL ON SCHEMA ground_truth FROM PUBLIC;
GRANT USAGE ON SCHEMA ground_truth TO etl_role;
GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA ground_truth TO etl_role;
SQL
