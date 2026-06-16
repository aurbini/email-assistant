# Agentic Email Assistant

A multi-agent email drafting system that uses LangGraph to orchestrate specialized AI agents — turning a short prompt into a polished, tone-aligned email in seconds.

## Features

- **Multi-agent pipeline**: Input parsing → intent detection → tone styling → personalization → drafting → review → routing
- **5 tone modes**: formal, casual, assertive, friendly, empathetic
- **9 intent categories**: outreach, follow-up, apology, information, and more
- **Personalization memory**: JSON-backed user profiles that learn from your edits
- **MCP routing**: OpenAI model fallback (e.g. gpt-4o-mini → gpt-3.5-turbo), configurable in `config/mcp.yaml`
- **Streamlit UI**: Live preview, editable drafts, copy/export to email client or PDF

## Architecture

```
User Prompt
    │
    ▼
┌─────────────────┐
│  Input Parser   │  Extract intent, recipient, key points
└────────┬────────┘
         ▼
┌─────────────────┐
│ Intent Detector │  Classify: outreach, follow-up, apology...
└────────┬────────┘
         ▼
┌─────────────────┐
│  Tone Stylist   │  Apply formal / casual / assertive style
└────────┬────────┘
         ▼
┌─────────────────┐
│ Personalization │  Inject user profile & past drafts
└────────┬────────┘
         ▼
┌─────────────────┐
│  Draft Writer   │  Generate subject + body
└────────┬────────┘
         ▼
┌─────────────────┐
│ Review Agent    │  Grammar, tone, coherence check
└────────┬────────┘
         ▼
┌─────────────────┐
│ Router Agent    │  Retry / fallback / log to memory
└─────────────────┘
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys (optional)

Copy `.env.example` to `.env` and add your keys:

```bash
cp .env.example .env
```

The app runs in **demo mode** without an API key, using deterministic mock responses. For production-quality drafts, set `OPENAI_API_KEY` in `.env`.

### 3. Run the UI

```bash
streamlit run src/ui/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Deployment

### Option A: Streamlit Community Cloud (easiest, free)

Best for demos and coursework — no server management.

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Email assistant app"
   git remote add origin https://github.com/YOUR_USER/email-assistant.git
   git push -u origin main
   ```

2. **Deploy at [share.streamlit.io](https://share.streamlit.io)**
   - Sign in with GitHub
   - Click **New app**
   - Repository: `YOUR_USER/email-assistant`
   - Branch: `main`
   - Main file path: `src/ui/streamlit_app.py`
   - Click **Deploy**

3. **Add your API key in Secrets** (Settings → Secrets):
   ```toml
   OPENAI_API_KEY = "sk-your-key-here"
   ```

4. **Reboot the app** — it will be live at `https://YOUR_APP.streamlit.app`

> Do not commit `.env` or `.streamlit/secrets.toml` — use Streamlit Cloud Secrets instead.

---

### Option B: Docker (any cloud / VPS)

Works on Railway, Render, Fly.io, Azure, or your own server.

```bash
docker build -t email-assistant .
docker run -p 8501:8501 -e OPENAI_API_KEY=sk-your-key-here email-assistant
```

Open [http://localhost:8501](http://localhost:8501).

**Railway / Render quick deploy:**
1. Connect your GitHub repo
2. Set build to use the `Dockerfile`
3. Add environment variable: `OPENAI_API_KEY`
4. Expose port `8501`

---

### Option C: Run on a VPS (manual)

```bash
# On the server
git clone https://github.com/YOUR_USER/email-assistant.git
cd email-assistant
python -m pip install -r requirements.txt

# Set API key
export OPENAI_API_KEY=sk-your-key-here

# Run in background
nohup python -m streamlit run src/ui/streamlit_app.py \
  --server.port=8501 --server.address=0.0.0.0 --server.headless=true &
```

Use nginx or a firewall to expose port 8501, or put a reverse proxy in front.

---

### Deployment checklist

| Item | Notes |
|------|-------|
| `OPENAI_API_KEY` | Required for real LLM output (set as secret/env var) |
| Main file | `src/ui/streamlit_app.py` |
| Memory / profiles | Stored on disk — resets on Streamlit Cloud free tier restarts |
| PDF export | Uses system fonts (Arial on Windows, DejaVu in Docker) |

### 4. Docker (local)

```bash
docker build -t email-assistant .
docker run -p 8501:8501 -e OPENAI_API_KEY=sk-your-key-here email-assistant
```

## Project Structure

```
email-assistant/
├── src/
│   ├── agents/
│   │   ├── input_parser_agent.py
│   │   ├── intent_detection_agent.py
│   │   ├── tone_stylist_agent.py
│   │   ├── draft_writer_agent.py
│   │   ├── personalization_agent.py
│   │   ├── review_agent.py
│   │   └── router_agent.py
│   ├── workflow/
│   │   └── langgraph_flow.py
│   ├── ui/
│   │   └── streamlit_app.py
│   ├── memory/
│   │   ├── user_profiles.json
│   │   └── profile_store.py
│   └── integrations/
│       ├── llm_router.py
│       └── openai_client.py
├── data/
│   └── tone_samples/
├── config/
│   └── mcp.yaml
├── Dockerfile
└── requirements.txt
```

## Agent Details

| Agent | Role |
|-------|------|
| **Input Parser** | Validates prompt, extracts recipient, key points, constraints |
| **Intent Detection** | Classifies email type (outreach, follow-up, apology, etc.) |
| **Tone Stylist** | Sets vocabulary, structure, and style guidelines per tone |
| **Personalization** | Injects sender profile, sign-off, and prior draft context |
| **Draft Writer** | Generates subject line and full email body |
| **Review & Validator** | Checks grammar, tone alignment, coherence; suggests fixes |
| **Router & Memory** | Handles retry/fallback logic and logs drafts to profile |

## MCP Routing

Edit `config/mcp.yaml` to configure:

- Default and fallback OpenAI models
- Per-agent temperature settings
- Retry conditions (rate limits, validation failures)
- Logging of model switches

When the primary model fails, the router automatically falls back to the secondary model and logs the switch in the UI.

## Memory & Personalization

User profiles are stored in `src/memory/user_profiles.json`. The system:

- Remembers your name, company, role, and sign-off style
- Logs generated drafts (last 20)
- Tracks edits you make to generated text
- Uses edit history to inform future tone preferences

## Programmatic Usage

```python
from src.workflow.langgraph_flow import generate_email

result = generate_email(
    prompt="Follow up with the client about the proposal deadline",
    tone="formal",
    intent="follow_up",
    metadata={"recipient": "Jane Smith"},
)

print(result["subject"])
print(result["final_body"])
```

## Demo Video Checklist

1. Enter a prompt → show pipeline agents activating
2. Change tone (formal → casual) → regenerate and compare
3. Show review scores and validation panel
4. Edit the draft → save to memory
5. (Optional) Trigger a model fallback to show the MCP routing log

## License

MIT
