# Deploying to Fly.io

The live setup runs the same containers as Docker Compose, as three Fly.io apps and a managed Postgres.
Only the UI is public.

```
visitor ──https──▶ ecom-support-ui (Streamlit, public)
                     │ signed JWT            │ X-Customer-Email
                     ▼ private network       ▼ private network
               ecom-support-agent ──────▶ ecom-support-platform
               (FastAPI, LangGraph)        (mock orders, stock, returns)
                     │
                     ├──▶ Fly Managed Postgres (conversations, customer memory)
                     └──▶ OpenAI, Pinecone
```

| Piece | Size | Cost per month (December 2026) |
|---|---|---|
| UI | 512 MB, suspended when nobody is connected | up to $3.69 |
| Agent | 512 MB, always on (measured peak: 195 MB) | $3.69 |
| Mock platform | 256 MB, always on | $2.19 |
| Postgres, Developer plan | 256 MB, 1 GB storage, daily backup kept 1 day | $4.00 |
| **Total** | | **about $14, plus OpenAI and Pinecone usage** |

Redis, Prometheus and Grafana are not deployed. The app does not use Redis yet, and Fly shows CPU, memory
and logs for each app.

## Why Fly.io and not Vercel

The app is a set of long-running, stateful containers, and that decides the platform.

| | Fly.io | Vercel | Render | Railway |
|---|---|---|---|---|
| Runs our Dockerfiles | Yes | Yes, in beta | Yes | Yes |
| Streamlit sessions (WebSocket, state in memory) | Kept: one machine | Cut after 5 minutes (Hobby) or 800 s (Pro); a reconnect can reach another instance and lose the chat | Kept | Kept |
| Returns in the mock store, rate limits, conversation locks (all in process) | Kept: one machine | Lost after 5 idle minutes; split across instances under load | Kept | Kept |
| Private services | Yes | Yes, in beta | Yes | Yes |
| Estimated cost per month | $14 | Not estimated | $27 | $5 to $10 |
| Setup | CLI and account already in use | New | New | New; its older config files stop working on 2027-01-01 |

**When Vercel becomes the right choice:** if a Next.js chat page replaces Streamlit. That page would suit
Vercel well and could call the agent on Fly.io. The agent itself would also need shared rate limits and
locks (see [Scaling notes](architecture.md#scaling-notes)) and a real platform API before it could move.

## First deployment

You need `flyctl` (logged in), the Pinecone index already filled (README, Quick start), and
`OPENAI_API_KEY` and `PINECONE_API_KEY` in `.env`.

```bash
fly orgs list                                     # choose the organization
FLY_ORG=personal deploy/fly/deploy.sh setup       # apps, Postgres, secrets. Billing starts here
deploy/fly/deploy.sh release                      # build and deploy
deploy/fly/deploy.sh smoke                        # health, privacy and a real conversation
```

Then open `https://ecom-support-ui.fly.dev`. If the names are taken, set `APP_PREFIX` on every command.

**Choose an organization with no other apps.** Every app in a Fly organization shares one private network,
and the mock platform trusts any caller on it.

**Set a budget in the OpenAI dashboard too.** Anyone with the link can chat. `AGENT_DAILY_TURN_LIMIT` (300
turns a day for all visitors) limits spending, but the count restarts whenever the agent restarts.

## Later deployments

Run `deploy/fly/deploy.sh release` again, or use **Actions → Deploy** on GitHub. The workflow is manual,
appears once it is on the default branch, and needs a repository secret:

```bash
fly tokens create org -o personal --expiry 2160h | gh secret set FLY_API_TOKEN   # 90 days
```

Each app has one machine, so a release interrupts it for a few seconds and clears open UI chats.

## Operations

| Task | Command |
|---|---|
| Logs | `fly logs -a ecom-support-agent` |
| Change a setting | Edit `deploy/fly/*.toml`, then release |
| Change a key | `fly secrets import -a ecom-support-agent`, then paste `NAME=value` and press Ctrl+D |
| Metrics | `fly proxy 18000:8000 -a ecom-support-agent`, then open `http://localhost:18000/metrics` |
| Roll back | `fly releases -a <app> --image`, then `fly deploy -a <app> -c deploy/fly/<name>.toml --ha=false --image <image>` |
| Take the demo offline | `fly scale count 0 -a ecom-support-ui` |

To remove everything, run `fly apps destroy` for each app and `fly mpg destroy` for the database. This
permanently deletes the stored conversations.

## Limits of this setup

- **One machine per app.** Don't scale out before moving rate limits and locks out of the process.
- **The store is a mock.** Its returns and subscriptions reset when the platform restarts, while the
  agent's own memory of them stays in Postgres.
- **Sign-in is a demo.** Visitors pick Alice, Bob or Carl from a menu. Real customers need a real login that
  issues the agent's tokens.
- **uvicorn runs the mock platform** through its built-in WSGI support, which is deprecated. A test fails
  if a uvicorn upgrade removes it; `gunicorn` or `a2wsgi` would replace it.
