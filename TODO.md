# TODO, lab-ai-prediction

App Streamlit do laboratório para ML preditivo em saúde com dados do DataSUS. Último commit na main em 25/10/2026 (PR #12).

---

## STATUS ATUAL DO ROADMAP

### Concluido e deployado
- [x] **LAB-218: hiv_pos em três estados, sem resultado deixa de ser negativo** (commit `a02ca42`, PR #12)

### EM PROGRESSO (parado aqui, para retomar)
- [ ] **A preencher pelo Fabiano** (Linear, time LAB): nada em andamento registrado no repositório.
  - **Como retomar:** `cd ~/Projetos/lab-ai-prediction && git log --oneline | head` e `pytest -m "not network" -q`

### PROXIMOS PASSOS NA ORDEM
- [ ] **A definir com o Fabiano**: sem item aberto registrado no repositório.

---

## INFRA
- Streamlit Cloud: lab-ai-prediction.streamlit.app (vercel.json só redireciona para ele).
- CI: .github/workflows/ci.yml roda `pytest -m "not network" -q` e ruff, em Python 3.11.

## HISTORICO
- Sem PROGRESS.md neste projeto. Histórico anterior está nos commits e PRs do GitHub.
