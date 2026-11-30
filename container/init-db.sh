#!/bin/bash
set -euo pipefail
# Generated hex secret, passed as a psql variable and quoted as an SQL literal.
app_password="$(cat /opt/state/pg-app-password)"
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
  --set=app_password="$app_password" <<'SQL'
CREATE ROLE artex LOGIN PASSWORD :'app_password' NOSUPERUSER NOCREATEDB NOCREATEROLE;
CREATE DATABASE artex OWNER artex;
REVOKE CONNECT ON DATABASE postgres FROM PUBLIC;
SQL
