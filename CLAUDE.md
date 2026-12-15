# lab-ai-prediction

## Estado e turno da noite
- Estado: ler TODO.md (EM PROGRESSO, depois PROXIMOS PASSOS NA ORDEM) e BACKLOG.md na raiz antes de agir. A /stop atualiza o TODO.md.
- Turno da noite (/night-review): branch noite/AAAA-MM-DD, relatório NOITE-AAAA-MM-DD.md na raiz, só commit local.
- Push de branch própria e PR em rascunho, quando o Fabiano pediu o trabalho: ok. Push na main, merge, deploy, publicação e envio externo: só com ok explícito dele (no turno da noite, nada disso).
- Segredo, .env e dado de paciente nunca entram em TODO, BACKLOG, CLAUDE.md ou relatório.

## Sobre
App Streamlit do laboratório: pipeline de ML em saúde (coorte, features, treino, calibração, SHAP, relatório) sobre microdados do DataSUS, base própria ou benchmarks. Python 3.11. Publicado em lab-ai-prediction.streamlit.app. Issues no Linear, time LAB.

## Comandos
- Instalar: `pip install -r requirements.txt` (testes e lint: `pip install -r requirements-dev.txt`).
- Rodar: `streamlit run app.py` (porta 8501 no .claude/launch.json).
- Testes offline: `pytest -m "not network" -q`. Os testes com marcador network baixam dados reais do DataSUS e só rodam com `RUN_NETWORK_TESTS=1`.
- Lint: `ruff check core pages tests` (no CI não bloqueia).

## Estrutura
- app.py: home; pages/: telas (analise, benchlab, benchmarks, calibracao, datasus, deploy, relatorio, upload).
- core/: data (downloaders e leitores por sistema), features, models (pipeline, evaluation, metrics), outcomes (um arquivo por desfecho), benchlab, methodology.py.
- tests/: testes; docs/: documentação por sistema do DataSUS; scripts/: sync_awesome_catalog.py.
- .claude/skills/datasus-* e .claude/agents/: skills e agentes do pipeline DataSUS.
- Dado bruto e processado (data/raw, data/processed) fica fora do git.
