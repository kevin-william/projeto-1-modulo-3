# Agente Cognitivo de Bulas Médicas e Interações Medicamentosas

Assistente informativo de bulas médicas e interações medicamentosas construído com **LangChain** e **LangGraph**, integrando chains estruturadas (LCEL e `@chain`), ferramentas determinísticas e semânticas, **openFDA Drug Label**, serviço interno HTTP, **Text-to-Query** seguro em SQLite, busca vetorial sobre índice **FAISS** existente, memória de curto e longo prazo (**CoALA**), verificação factual por inferência de linguagem natural (NLI), interface **Streamlit** e avaliação de qualidade e trajetória no **LangSmith**.

> **Aviso informativo:** este projeto tem finalidade acadêmica e informativa. As respostas referenciam fontes consultadas e apresentam limitação explícita quando há evidência insuficiente ou conflito, não substituindo orientação médica ou farmacêutica.

## Requisitos de Ambiente

- **Sistema operacional:** Windows (PowerShell) ou Linux/macOS
- **Python:** 3.12 (validado em Python 3.12.6)
- **Dependências base:** listadas em `requirements.txt`
- **Versões principais validadas:** `langchain==1.6.0`, `langchain-core==1.9.4`, `langchain-community==0.4.2`, `langgraph==1.3.3`, `langsmith==0.16.12`, `faiss-cpu==1.16.1`, `pydantic==2.14.4`, `httpx==0.29.0`, `streamlit==1.68.0`, `pytest==9.2.0`

## Reconstituição do Ambiente e Execução Inicial

```powershell
# 1. Criar e ativar o ambiente virtual Python 3.12
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias do nucleo
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Copiar configuracao de exemplo (modo simulado funciona sem credenciais)
Copy-Item .env.example .env

# 4. Inicializar o banco relacional SQLite (idempotente)
.\.venv\Scripts\python.exe scripts/inicializar_banco_de_dados.py

# 5. Executar a suite de testes automatizados
.\.venv\Scripts\python.exe -m pytest -v

# 6. Iniciar a interface conversacional Streamlit
.\.venv\Scripts\streamlit.exe run aplicacao_streamlit.py
```

## Interface Streamlit

A aplicação [aplicacao_streamlit.py](aplicacao_streamlit.py) conecta-se exclusivamente ao `OrquestradorDeConversa`, permitindo seleção de perfil sintético, identificador de sessão, modo (`simulado` ou `opencode_go`), início de nova conversa, visualização das memórias de longo prazo isoladas por perfil, inspeção sanitizada das ferramentas acionadas e exibição do selo de verificação factual e lógica.

```powershell
.\.venv\Scripts\streamlit.exe run aplicacao_streamlit.py
```

## Modos de Execução

- **Modo simulado (`MODO_DE_EXECUCAO_DO_MODELO=simulado`):** executa de forma determinística e offline sem exigir chaves de API, ideal para avaliação reprodutível.
- **Modo real (`MODO_DE_EXECUCAO_DO_MODELO=opencode_go`):** utiliza chamadas diretas aos modelos do **OpenCode Go** (`OPENCODE_GO_API_KEY`), consultas ao vivo na **openFDA Drug Label**, verificação factual NLI e rastreamento/avaliação no **LangSmith** (`LANGSMITH_API_KEY`).

## Estrutura Atual do Projeto

- `fonte/configuracao/`: configuração tipada de ambiente (`ConfiguracaoDoSistema`), contratos Pydantic de domínio (`contratos_de_dominio.py`) e os nove protocolos neutros entre blocos (`protocolos_de_dominio.py`).
- `fonte/adaptadores/`: `AdaptadorChatOpenCodeGo` (protocolos Anthropic Messages e OpenAI, via `httpx`), `AdaptadorModeloSimulado` (determinístico, offline), `FabricaDeModelos` (escolha explícita, sem troca silenciosa) e `VetorizadorCompativelComBulas`.
- `fonte/cadeias/`: templates reutilizáveis (`PromptTemplate`, `ChatPromptTemplate`, framework PTCF + Few-Shot + Chain-of-Thought), parser estruturado JSON com recuperação limitada (`AnalisadorDeSaidaComRecuperacao`), composição imperativa (`@chain`), declarativa (`LCEL |`), cadeias sequenciais/paralelas (`RunnableParallel`) e roteamento dinâmico de consultas.
- `fonte/observabilidade/`: `RegistradorDeExecucaoDoAgente` (`BaseCallbackHandler`) com registro de latência, falhas e sanitização de segredos.
- `fonte/ferramentas/`: ferramentas determinísticas (`ferramentas_fixas.py`), ferramentas semânticas (`ferramentas_semanticas.py`), cliente da API pública **openFDA Drug Label** (`ferramenta_api_externa.py`), serviço HTTP interno em loopback (`servico_interno_protocolo.py`), **Text-to-Query** seguro somente leitura em SQLite com `set_authorizer` (`ferramenta_consulta_sql.py`), busca vetorial FAISS sobre acervo existente ou amostra portátil (`ferramenta_busca_vetorial.py`) e transformação de consulta Multi-Query (`transformador_de_consulta.py`).
- `cadernos/04_ferramentas_externas_sql_rag_diagnostico.ipynb`: caderno executável da Competência 4 (catálogo de ferramentas, APIs, Text-to-SQL e diagnóstico antes/depois no índice FAISS).
- `dados/amostra_bulas/` e `dados/indice_vetorial_amostra/`: amostra portátil reproduzível via `scripts/gerar_amostra_portatil_faiss.py`.
- `fonte/agente/`: construtor do agente ReAct moderno (`create_agent`, `MemorySaver`, `ToolErrorMiddleware`, `ModelCallLimitMiddleware` e poda por `@wrap_model_call`).
- `fonte/memoria/`: gerenciador de janela com `trim_messages` preservando mensagens de sistema e pares `tool_call`/`ToolMessage`.
- `cadernos/01_cadeia_executavel_mvp.ipynb`: caderno executável da Competência 1 (anatomia, maturidade, planejamento hierárquico, templates, JSON e LCEL vs `@chain`).
- `cadernos/02_agente_react_ferramentas_confiabilidade.ipynb`: caderno executável da Competência 2 (orquestradores, ReAct moderno, chains compostas/roteador, chamada real à openFDA, PTCF e confiabilidade).
- `scripts/inicializar_banco_de_dados.py`: criação idempotente das tabelas `medicamentos`, `interacoes_registradas`, `perfis_de_pacientes`, `medicamentos_do_paciente` e `historico_de_conversas` com proveniência explícita.
- `testes/`: suíte automatizada com `pytest`; `testes/dubles/` reúne dublês tipados em memória dos protocolos.

### Notas dos adaptadores

- **Streaming do OpenCode Go:** o adaptador real não entrega tokens de forma incremental; `stream` devolve um único bloco com a resposta completa. O modelo simulado entrega blocos incrementais.
- **Vetorizador:** reproduz o `feature-hashing-bulas-1024d-v1` do índice `piloto_jev.faiss`. Conferido contra os 4.174 vetores do índice integral, com diferença máxima abaixo de `1e-5`. O projeto anterior escolhia o radical farmacológico por iteração de um conjunto sem ordem definida; aqui a ordem é fixa e calibrada contra o índice.

### Reprodução dos cadernos 02 e 04

- No caderno 02, use `MODO_DA_API_EXTERNA=real` para executar a célula que consulta a openFDA pelo agente. O modelo de linguagem pode continuar em `simulado`.
- No caderno 04, use `MODO_DO_INDICE_VETORIAL=integral` para reproduzir o diagnóstico com o acervo integral. Informe `CAMINHO_DO_INDICE_FAISS_INTEGRAL` se o índice estiver em outro diretório. O modo `amostra` usa o índice portátil.

## Categorias de teste

`pytest.ini` registra os marcadores `unitario`, `integracao_local`, `integracao_real`, `opencode_go`, `openfda`, `faiss_integral`, `nli_real` e `langsmith`. A coleta padrão usa `-m "not integracao_real"` e não exige rede nem credenciais.

```powershell
.\.venv\Scripts\python.exe -m pytest                    # suíte padrão, offline
.\.venv\Scripts\python.exe -m pytest -m opencode_go     # teste autenticado (exige OPENCODE_GO_API_KEY)
.\.venv\Scripts\python.exe -m pytest -m openfda         # teste ao vivo da API openFDA Drug Label
.\.venv\Scripts\python.exe -m pytest -m faiss_integral  # validação do índice FAISS integral (4.174 trechos)
```

## Verificação factual e coerência

O verificador usa a revisão `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` do [mDeBERTa multilíngue para NLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli). Configure `MODO_DE_VERIFICACAO_FACTUAL=real` e injete `construir_verificador_factual(configuracao)` e `ValidadorDeCoerenciaLogica()` no orquestrador. A primeira execução baixa os pesos; o modo simulado usa um substituto determinístico conservador. Respostas sem evidências de ferramentas, com conflito, com avaliação neutra ou com verificação indisponível são bloqueadas. A checagem lógica cobre padrões explícitos e não garante detectar toda contradição.

O agente é construído com `create_agent` e ferramentas injetadas; o checkpoint e o histórico SQLite cumprem os papéis de executor e histórico associados às interfaces legadas `AgentExecutor` e `RunnableWithMessageHistory`. A persistência de episódios exige aprovação das duas verificações.

A revisão fixada foi testada localmente com três pares em português (sustentação, contradição e neutralidade); o arquivo de pesos teve o SHA-256 conferido. Esses exemplos não constituem validação clínica do modelo. Para repetir com o cache usado nesta verificação, defina `HF_HOME=saida/cache_huggingface` e execute `python -m pytest -m nli_real`.
