#!/usr/bin/env bash
# Deploy the support agent to Fly.io. Guide: docs/deployment.md
#
#   FLY_ORG=personal deploy/fly/deploy.sh setup     once: apps, Postgres ($4/month), secrets. Safe to re-run
#   deploy/fly/deploy.sh release                    build and deploy all three apps
#   deploy/fly/deploy.sh smoke                      test the live deployment (a few paid model calls)
#
# App names must be unique on Fly.io: set APP_PREFIX if "ecom-support" is taken.
# setup reads OPENAI_API_KEY and PINECONE_API_KEY from .env (or ENV_FILE) and never prints them.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PREFIX="${APP_PREFIX:-ecom-support}"
REGION="${FLY_REGION:-iad}"
ENV_FILE="${ENV_FILE:-$ROOT/.env}"
PLATFORM="$PREFIX-platform" AGENT="$PREFIX-agent" UI="$PREFIX-ui" DB="$PREFIX-db"

die() { echo "error: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }
command -v fly >/dev/null || die "install flyctl first: https://fly.io/docs/flyctl/install/"

has_secret() { fly secrets list -a "$1" --json | python3 -c '
import json, sys
sys.exit(not any(sys.argv[1] in (s.get("name"), s.get("Name")) for s in json.load(sys.stdin) or []))' "$2"; }

db_id() { fly mpg list --org "$FLY_ORG" --json | python3 -c '
import json, sys
print(next((c["id"] for c in json.load(sys.stdin) or [] if c.get("name") == sys.argv[1]), ""))' "$DB"; }

setup() {
  : "${FLY_ORG:?set FLY_ORG to the organization to deploy into (fly orgs list)}"
  for key in OPENAI_API_KEY PINECONE_API_KEY; do
    grep -Eq "^$key=[^[:space:]#]" "$ENV_FILE" || die "$key is missing from $ENV_FILE"
  done

  step "Apps in organization $FLY_ORG"
  local existing; existing="$(fly apps list --org "$FLY_ORG" --json)"
  for app in "$PLATFORM" "$AGENT" "$UI"; do
    if grep -q "\"$app\"" <<<"$existing"; then echo "$app exists"; else fly apps create "$app" --org "$FLY_ORG"; fi
  done

  step "Postgres (Developer plan, \$4/month)"
  local id; id="$(db_id)"
  if [ -n "$id" ]; then
    echo "$DB exists"
  else
    # The output holds the database password, so it is not shown.
    fly mpg create --name "$DB" --org "$FLY_ORG" --region "$REGION" --plan dev-256 --json >/dev/null
    id="$(db_id)"; [ -n "$id" ] || die "could not find the new database $DB; check: fly mpg list --org $FLY_ORG"
  fi
  if has_secret "$AGENT" AGENT_DATABASE_URL; then
    echo "$AGENT is already attached"
  else
    fly mpg attach "$id" -a "$AGENT" --variable-name AGENT_DATABASE_URL --hide-connection-string </dev/null
  fi

  step "Secrets"
  grep -E '^(OPENAI_API_KEY|PINECONE_API_KEY|LANGFUSE_(PUBLIC_KEY|SECRET_KEY|BASE_URL))=[^[:space:]#]' "$ENV_FILE" \
    | fly secrets import --stage -a "$AGENT"
  if has_secret "$AGENT" AGENT_JWT_SECRET && has_secret "$UI" AGENT_JWT_SECRET; then
    echo "AGENT_JWT_SECRET is already set"
  else
    local jwt; jwt="AGENT_JWT_SECRET=$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
    fly secrets import --stage -a "$AGENT" <<<"$jwt"
    fly secrets import --stage -a "$UI" <<<"$jwt"
  fi
  printf '\nSetup done. Next: deploy/fly/deploy.sh release\n'
}

release() {
  # --ha=false: exactly one machine per app (see the .toml files for why).
  step "$PLATFORM (private)"
  fly deploy "$ROOT" -c "$ROOT/deploy/fly/platform.toml" -a "$PLATFORM" --ha=false --no-public-ips --yes
  step "$AGENT (private)"
  fly deploy "$ROOT" -c "$ROOT/deploy/fly/agent.toml" -a "$AGENT" --ha=false --no-public-ips --yes \
    -e AGENT_BUSINESS_API_URL="http://$PLATFORM.internal:5000/api"
  step "$UI (public)"
  fly deploy "$ROOT/frontend" -c "$ROOT/deploy/fly/ui.toml" -a "$UI" --ha=false --yes \
    -e AGENT_API_URL="http://$AGENT.internal:8000" -e FLASK_API_URL="http://$PLATFORM.internal:5000/api"
  check_ui
}

check_ui() {
  step "https://$UI.fly.dev"
  curl -fsS --retry 5 --retry-delay 3 --retry-all-errors "https://$UI.fly.dev/_stcore/health"; echo
}

smoke() {
  check_ui
  step "Private apps have no public address"
  for app in "$PLATFORM" "$AGENT"; do
    [ "$(fly ips list -a "$app" --json | python3 -c 'import json, sys; print(len(json.load(sys.stdin) or []))')" = 0 ] \
      || die "$app has an IP address: check with fly ips list -a $app"
    echo "PASS  $app"
  done
  step "Conversation through $AGENT"
  fly ssh console -q -a "$AGENT" -C "python -m agent.smoke --knowledge"
}

case "${1:-}" in
  setup|release|smoke) "$1" ;;
  *) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
