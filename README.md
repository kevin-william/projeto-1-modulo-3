# Agente Cognitivo de Bulas Médicas e Interações Medicamentosas

Assistente informativo de bulas médicas e interações medicamentosas construído com **LangChain** (`1.6.0`) e **LangGraph** (`1.3.3`), integrando chains estruturadas (`LCEL` e `@chain`), roteamento dinâmico, ferramentas determinísticas e semânticas, **openFDA Drug Label**, serviço interno HTTP em loopback, **Text-to-Query** somente leitura em SQLite, busca vetorial sobre índice **FAISS** existente com transformação Multi-Query, memória de curto e longo prazo (**CoALA**), verificação factual por inferência de linguagem natural (NLI com `mDeBERTa-v3-base-mnli-xnli`), validação de coerência lógica, interface **Streamlit** e avaliação sistemática de qualidade e trajetória no **LangSmith**.

> **Aviso informativo:** este projeto tem finalidade exclusivamente acadêmica e informativa. As respostas referenciam fontes consultadas e apresentam limitação explícita quando há evidência insuficiente, fonte indisponível ou conflito factual/lógico, não substituindo orientação médica ou farmacêutica.

---

## Requisitos de Ambiente

- **Sistema operacional:** Windows (PowerShell) ou Linux/macOS
- **Python:** 3.12 (validado em Python 3.12.6)
- **Dependências:** listadas em `requirements.txt`
- **Versões principais validadas:** `langchain==1.6.0`, `langchain-core==1.9.4`, `langchain-community==0.4.2`, `langgraph==1.3.3`, `langsmith==0.16.12`, `faiss-cpu==1.16.1`, `pydantic==2.14.4`, `httpx==0.29.0`, `streamlit==1.68.0`, `pytest==9.2.0`

---

## Reprodução Rápida (Modo Simulado Offline)

O modo simulado executa integralmente sem chaves de API nem acesso à rede:

```powershell
# 1. Criar e ativar o ambiente virtual Python 3.12
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependências
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Copiar configuração de exemplo
Copy-Item .env.example .env

# 4. Inicializar o banco relacional SQLite (idempotente)
.\.venv\Scripts\python.exe scripts/inicializar_banco_de_dados.py

# 5. Executar a suíte completa de testes offline (153 testes)
.\.venv\Scripts\python.exe -m pytest -v

# 6. Executar a avaliação sistemática em modo local
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith --modo-local

# 7. Iniciar a interface conversacional Streamlit
.\.venv\Scripts\streamlit.exe run aplicacao_streamlit.py
```

---

## Modos de Execução (Simulado vs. Real)

- **Modo simulado (`MODO_DE_EXECUCAO_DO_MODELO=simulado`):** determinístico e offline, utilizando a amostra portátil FAISS (`dados/indice_vetorial_amostra/`), SQLite local, clientes simulados de API e verificador factual determinístico.
- **Modo real (`MODO_DE_EXECUCAO_DO_MODELO=opencode_go`):** utiliza chamadas autenticadas aos modelos do **OpenCode Go** (`OPENCODE_GO_API_KEY`), consultas ao vivo na **openFDA Drug Label** (`MODO_DA_API_EXTERNA=real`), acervo FAISS integral (`MODO_DO_INDICE_VETORIAL=integral` + `CAMINHO_DO_INDICE_FAISS_INTEGRAL`), verificação factual com o modelo **NLI real** (`MODO_DE_VERIFICACAO_FACTUAL=real`) e publicação de experimentos no **LangSmith** (`LANGSMITH_API_KEY`).

### Execução com Integrações Reais e Avaliação LangSmith

```powershell
# Testes isolados por marcador real
.\.venv\Scripts\python.exe -m pytest -m opencode_go -v     # OpenCode Go real (exige OPENCODE_GO_API_KEY)
.\.venv\Scripts\python.exe -m pytest -m openfda -v         # API pública openFDA Drug Label ao vivo
.\.venv\Scripts\python.exe -m pytest -m faiss_integral -v  # Índice FAISS integral (4.174 trechos)
$env:HF_HOME="saida/cache_huggingface"; .\.venv\Scripts\python.exe -m pytest -m nli_real -v
.\.venv\Scripts\python.exe -m pytest -m langsmith -v       # Integração isolada com LangSmith (exige LANGSMITH_API_KEY)

# Avaliação sistemática com NLI real + openFDA real (local)
$env:HF_HOME="saida/cache_huggingface"
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith --modo-local --modo-verificacao-factual real --modo-api-externa real --caminho-saida saida/relatorio_avaliacao_nli_real_openfda.json

# Publicação de experimento remoto no LangSmith (exige LANGSMITH_API_KEY válida com permissão de datasets)
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith --modo-remoto --modo-verificacao-factual real
```

---

## Arquitetura do Projeto

- `fonte/configuracao/`: configuração tipada de ambiente (`ConfiguracaoDoSistema`), contratos Pydantic de domínio (`contratos_de_dominio.py`) e nove protocolos neutros (`protocolos_de_dominio.py`) com inversão de dependências.
- `fonte/adaptadores/`: `AdaptadorChatOpenCodeGo` (protocolos Anthropic Messages e OpenAI via `httpx`), `AdaptadorModeloSimulado` (determinístico), `FabricaDeModelos` (sem fallback silencioso) e `VetorizadorCompativelComBulas` (`feature-hashing-bulas-1024d-v1`, calibrado contra os 4.174 vetores do índice integral com erro máximo `< 1e-5`).
- `fonte/cadeias/`: templates reutilizáveis (`PromptTemplate`, `ChatPromptTemplate`, PTCF + Few-Shot + Chain-of-Thought), parser estruturado JSON com recuperação limitada (`AnalisadorDeSaidaComRecuperacao`), composição imperativa (`@chain`), declarativa (`LCEL |`), paralela (`RunnableParallel`) e roteamento dinâmico.
- `fonte/observabilidade/`: `RegistradorDeExecucaoDoAgente` (`BaseCallbackHandler`) com latência, falhas e sanitização automática de segredos.
- `fonte/ferramentas/`: ferramentas determinísticas (`ferramentas_fixas.py`), semânticas (`ferramentas_semanticas.py`), cliente **openFDA Drug Label** (`ferramenta_api_externa.py`), serviço interno HTTP em loopback (`servico_interno_protocolo.py`), **Text-to-Query** somente leitura com `set_authorizer` (`ferramenta_consulta_sql.py`), busca vetorial FAISS (`ferramenta_busca_vetorial.py`) e transformação Multi-Query (`transformador_de_consulta.py`).
- `fonte/memoria/`: gerenciamento de janela por poda (`trim_messages`) com sumarização incremental (`gerenciador_de_janela.py`), persistência atômica de turnos (`repositorio_de_sessoes.py`), extração de fatos declarados (`fatos_declarados.py`), reconhecimento de intenção (`reconhecedor_de_intencao.py`) e memória de longo prazo CoALA isolada por perfil (`memoria_de_longo_prazo.py`).
- `fonte/verificacao/`: verificação factual por NLI (`verificador_factual.py`, suportando substituto determinístico e `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` rev `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`) e guardrail de coerência lógica (`validador_de_coerencia.py`).
- `fonte/agente/`: agente ReAct moderno (`create_agent`, `MemorySaver`, `ToolErrorMiddleware`, `ModelCallLimitMiddleware` e poda por `@wrap_model_call`) e agente integrador único (`OrquestradorDeConversa`).
- `aplicacao_streamlit.py`: interface conversacional conectada exclusivamente ao `OrquestradorDeConversa`, com troca de perfil/sessão/modo, botão de nova conversa, painel de memórias de longo prazo, inspeção sanitizada de ferramentas e selo de verificação factual/lógica.
- `avaliacao/`: conjunto Ground Truth versionado (`1.0.0`), avaliadores compatíveis com LangSmith (`intermediate_step_correctness`, `corretude_semantica` e `verificacao_factual`) e executor CLI local/remoto.
- `scripts/`: inicialização idempotente do SQLite (`inicializar_banco_de_dados.py`) e geração da amostra portátil FAISS (`gerar_amostra_portatil_faiss.py`).
- `testes/`: suíte automatizada (`pytest`) com 153 testes offline + 5 marcadores de integração real e dublês tipados em `testes/dubles/`.

---

## Mapa dos Cinco Cadernos (Competências 1 a 5)

| Caderno | Competência | Escopo Demonstrado |
|---|---|---|
| [cadernos/01_cadeia_executavel_mvp.ipynb](cadernos/01_cadeia_executavel_mvp.ipynb) | Competência 1 | Anatomia de agentes, maturidade, planejamento hierárquico, templates, saída JSON e comparação `@chain` vs. `LCEL`. |
| [cadernos/02_agente_react_ferramentas_confiabilidade.ipynb](cadernos/02_agente_react_ferramentas_confiabilidade.ipynb) | Competência 2 | Cadeias compostas, roteador dinâmico, prompt PTCF, callbacks, agente ReAct moderno (`create_agent`), confiabilidade e chamada à openFDA (`MODO_DA_API_EXTERNA=real` opcional). |
| [cadernos/03_memoria_curto_longo_prazo_chatbot.ipynb](cadernos/03_memoria_curto_longo_prazo_chatbot.ipynb) | Competência 3 | Memória de curto prazo (poda + resumo incremental), memória CoALA de longo prazo isolada por perfil, reconhecimento de intenção e chatbot multi-turno. |
| [cadernos/04_ferramentas_externas_sql_rag_diagnostico.ipynb](cadernos/04_ferramentas_externas_sql_rag_diagnostico.ipynb) | Competência 4 | Ferramentas fixas/semânticas, APIs externa e interna, Text-to-Query seguro em SQLite e diagnóstico antes/depois no índice FAISS (`MODO_DO_INDICE_VETORIAL=amostra` ou `integral`). |
| [cadernos/05_agente_integrador_verificacao_langsmith.ipynb](cadernos/05_agente_integrador_verificacao_langsmith.ipynb) | Competência 5 | Agente integrador único, equivalência moderna frente a `create_openai_tools_agent`/`AgentExecutor`/`RunnableWithMessageHistory`, verificação factual NLI/coerência e análise da avaliação sistemática por modo. |

---

## Verificação Factual, Coerência e Equivalência Moderna

O verificador factual utiliza a revisão fixada `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` de [MoritzLaurer/mDeBERTa-v3-base-mnli-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli). Respostas sem evidências de ferramentas, com fonte indisponível, classificação neutra/contraditória ou reprovadas na coerência lógica são bloqueadas com mensagem explícita de limitação e não são promovidas à memória episódica.

Em conformidade com a Aula 08, o agente é construído com `create_agent` e middlewares (`ToolErrorMiddleware`, `ModelCallLimitMiddleware`, `@wrap_model_call`), enquanto `OrquestradorDeConversa`, `MemorySaver` e os repositórios SQLite cumprem os papéis associados às interfaces legadas `create_openai_tools_agent`, `AgentExecutor` e `RunnableWithMessageHistory`.

---

## Artefatos de Entrega e Evidências

- **Relatório técnico ABNT (local, fora do Git):** `saida/entrega/kevin_rodrigues_ai-agents_langchain-agents.pdf` (fonte em `docs/relatorio_tecnico.md`).
- **Roteiro do vídeo de demonstração (local, fora do Git):** `docs/roteiro_video_demonstracao.md`.
- **Relatórios de avaliação exportados (locais, fora do Git):**
  - `saida/relatorio_avaliacao_langsmith.json` (modo `simulado_local` + juiz `deterministico_simulado`);
  - `saida/relatorio_avaliacao_nli_real_openfda.json` (modo local com **NLI real `mDeBERTa` + `openFDA` real**).
- **Vídeo de demonstração (Google Drive institucional):** _[Inserir link validado após a gravação e publicação no Google Drive pelo aluno]_.
