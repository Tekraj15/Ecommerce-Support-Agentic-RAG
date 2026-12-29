# Phase 4 record

Date: 2026-12-29 · Branch: `feat/conversation-layer`

## Exit criteria (plan §10)

| Criterion | Status |
|---|---|
| The agent is the default backend | **Met.** The Streamlit UI and compose use only the agent service. |
| No references to Rasa remain | **Met for everything that runs or configures the system.** What remains is version 1 history (README roadmap and History, migration plan, phase records), the eval-data provenance (`evals/router/source/rasa_nlu.yml` and the cases built from it), and the parity tests that keep the retired bot's stories as regression checks. |
| Docs are updated | **Met.** The README is rewritten around the agent, and `docs/architecture.md` was added. |

## Removed (ShipNod decision: option A)

| Removed | Why |
|---|---|
| `rasa/` (domain, config, endpoints, stories, rules, actions, `Dockerfile.actions`) | Replaced by the agent service |
| `requirements-rasa.txt` | Rasa's own environment |
| `rasa-sdk` from the requirements | The action-server bridge (the fresh install drops from 151 to 132 packages) |
| `rasa` and `actions` compose services, `RASA_ENDPOINT` | The Rasa runtime |
| Streamlit's Rasa path and `CHAT_BACKEND` | The agent is the only chat backend |
| `api/utils/users.py`, `api/utils/redis_manager.py` | Broken and unused (Appendix A #11, #12); customer memory is the LangGraph store |
| `config.py` Rasa settings and `RedisSessionManager` | Rasa-era leftovers |

**Kept:**
- `rasa/data/nlu.yml` moved to `evals/router/source/rasa_nlu.yml`, because 66 router test cases are
  built from it. Regenerating them from the new location gives an identical file.
- `requirements-rag.txt` was renamed to `requirements.txt`, the single Python environment.
- **The legacy RAG pipeline stays** (`/api/rag/query`, `AgenticRAGController`, the `legacy` knowledge
  backend and eval pipeline), so the live evals can compare it with the corrective pipeline. Remove
  it after that comparison.

## Validation

- **Tests and lint:** all tests pass in the dev venv and in a fresh venv from `requirements.txt`
  (132 packages; `rasa_sdk` absent). ruff is clean across all of `api/` for the first time (the
  broken legacy files are gone).
- **Compose:** the default stack is postgres, redis, flask-api, agent-api and streamlit; the
  observability profile adds Prometheus and Grafana.
- **UI:** Streamlit `AppTest` ran chat, the confirmation buttons and return creation against a
  live agent.
- **CI:** results are recorded on the commit (the compose build and boot verifies the images).
