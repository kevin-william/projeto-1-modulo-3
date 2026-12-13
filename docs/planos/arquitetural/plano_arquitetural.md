# Plano Arquitetural — Agente Cognitivo de Bulas Médicas e Interações Medicamentosas

> **Índice de tarefas atômicas:** [tarefas/index.md](tarefas/index.md) (12 tarefas ordenadas, 1 commit por tarefa).

> A seção 5 liga os 29 critérios do enunciado e da rubrica fornecidos pelo aluno às tarefas e às evidências de aceite.

---

## 1. Visão Geral do Sistema e Decisões Arquiteturais

| Dimensão | Decisão Técnica | Referência (Aulas / Enunciado) |
|---|---|---|
| **Domínio** | Assistente informativo de bulas e interações. Combina trechos de bulas, dados estruturados e contexto de sessão sintético. As respostas referenciam a fonte e apresentam uma limitação quando falta sustentação. | Domínio do projeto anterior. |
| **Padrão Arquitetural** | **Híbrido (Deliberativo + Reativo)** — planeja decomposição de consultas multi-medicamento e seleciona ferramentas dinamicamente em ciclo *Thought -> Action -> Observation*, reagindo a respostas das ferramentas e validações. | Aula 01 (5 pilares e espectro de maturidade agêntica). |
| **LLM Principal** | **Adaptador direto para OpenCode Go** (`AdaptadorChatOpenCodeGo`, herdando `BaseChatModel` do `langchain_core`), via `httpx`, suportando protocolo Anthropic Messages (`/messages`) e compatibilidade OpenAI (`/chat/completions`), `bind_tools`, `invoke`, `batch` e `stream` (fallback controlado), com **modo simulado (dummy) explícito** para avaliação sem credenciais. | Enunciado (alternativa dummy) + `projeto-1-modulo-3-pos`. |
| **Orquestração Moderna + Equivalência de Rubrica** | Uso da arquitetura moderna ensinada nas Aulas 03–08 (`create_agent`, `MemorySaver` / estado nativo de mensagens, `trim_messages`, roteamento LCEL com `RunnableLambda`/ramificação) **com documentação explícita da equivalência técnica** frente aos construtos legados citados no portal (`initialize_agent`, `RouterChain`, `ConversationBufferMemory`, `create_openai_tools_agent`, `AgentExecutor`, `RunnableWithMessageHistory`). | Aula 08, seção 7 (flexibilização oficial de rubricas legadas). |
| **Base Vetorial (FAISS Existente)** | Reusar `piloto_jev.faiss` e metadados do projeto anterior (4.174 trechos, `feature-hashing-bulas-1024d-v1`, `IndexFlatIP`). A amostra portátil é selecionada explicitamente e identificada nos resultados. O diagnóstico acadêmico usa o acervo integral. | Competência 4 + Aulas 04 e 06. |
| **Banco Estruturado (SQLite)** | Banco relacional SQLite com tabelas de `medicamentos`, `interacoes_registradas`, `perfis_de_pacientes`, `medicamentos_do_paciente` e `historico_de_conversas`, consultado via **Text-to-Query seguro** (conexão somente leitura, acesso restrito às tabelas de referência e limites de execução). | Competência 4 + Aula 06. |
| **API Externa Real + Serviço Interno** | **API externa real pública (sem custo de chave):** **openFDA Drug Label** via `httpx` para consultar advertências, contraindicações e reações adversas descritas nas bulas dos EUA. **API interna em background thread** (HTTP local, padrão Aula 07) para protocolo clínico de severidade de interações. | Competências 2 e 4 + Aulas 03 e 07. |
| **Memória (Taxonomia CoALA)** | A sessão ativa usa checkpoint e poda. O SQLite guarda o histórico durável por perfil e sessão. A memória semântica guarda fatos declarados pelo perfil e a episódica recebe episódios aprovados. As regras procedurais ficam nas políticas e no prompt. | Competência 3 + Aulas 04 e 05. |
| **Verificação Embutida** | Classificar cada afirmação clínica frente às fontes e verificar coerência antes de exibir a resposta. Devolver uma limitação diante de evidência insuficiente, conflito ou falha e gravar como episódio verificado somente após aprovação. | Competência 5 + Aula 07. |
| **Observabilidade e Avaliação** | **Callbacks personalizados** (`BaseCallbackHandler`) + **LangSmith** (`LANGSMITH_TRACING`, dataset Ground Truth, avaliador de trajetória `intermediate_step_correctness` e avaliador semântico *LLM-as-a-judge*) + exportação dos resultados para o relatório. | Competências 2 e 5 + Aulas 04, 07 e 08. |
| **Interface** | **Streamlit** (`aplicacao_streamlit.py`) com chat multi-turno, gerenciamento de `session_state`, inspeção de chamadas de ferramentas, fontes e justificativas curtas, painel de memória ativa e selo de verificação factual/lógica. | Competência 5 + Aula 08. |

---

## 2. Convenções da Skill `guia-padrao-projeto`

Todo o código em `c:\workspace\python\projeto-2-modulo-3-pos` obedecerá estritamente à skill:
- **Idioma de domínio:** 100% português sem acento em diretórios, módulos, classes, funções, variáveis e constantes.
- **Zero siglas ou abreviações de domínio:** em vez de `rag`, `nli`, `db`, `cfg`, `msg`, `qtd`, `res`, usar `busca_semantica`, `inferencia_de_linguagem_natural`, `banco_de_dados`, `configuracao`, `mensagem`, `quantidade`, `resultado`.
- **Inglês permitido apenas para:** bibliotecas, frameworks, APIs externas e padrões consagrados (`BaseChatModel`, `ChatPromptTemplate`, `FAISS`, `RunnableLambda`, `BaseCallbackHandler`, `Strategy`, `Factory`, `Repository`, `Adapter`).
- **PEP 8:** `PascalCase` para classes, `snake_case` para funções/variáveis, `UPPER_SNAKE_CASE` para constantes; classes como substantivos, funções como verbos no infinitivo.
- **Atomicidade e narrativa:** cada função tem responsabilidade única e o fluxo principal lê-se como uma história do domínio.

---

## 3. Estrutura de Diretórios Proposta

```text
c:\workspace\python\projeto-2-modulo-3-pos/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── pytest.ini                                # T01 cria o arquivo, T02 configura os marcadores
├── docs/                                      # Ignorada pelo Git (planejamento e notas locais)
│   ├── plano_arquitetural.md
│   ├── validar_plano.py                       # Validacao dos documentos locais
│   └── tarefas/
├── dados/
│   ├── amostra_bulas/                         # Subconjunto portatil de bulas para reproducao sem caminho externo
│   ├── indice_vetorial_amostra/               # Indice FAISS portatil de fallback
│   └── banco_medicamentos.sqlite3             # Gerado/populado por script deterministico
├── fonte/                                     # Pacote Python principal (reutilizavel no modulo LangGraph)
│   ├── __init__.py
│   ├── configuracao/
│   │   ├── configuracao_do_sistema.py         # Leitura tipada de ambiente (.env) com Pydantic
│   │   ├── protocolos_de_dominio.py           # Protocolos neutros entre blocos (T02)
│   │   └── contratos_de_dominio.py            # Modelos Pydantic (SaidaEstruturada, Interacao, Verificacao, etc.)
│   ├── adaptadores/
│   │   ├── adaptador_opencode_go.py           # BaseChatModel direto para OpenCode Go (Anthropic / OpenAI-compatible)
│   │   ├── adaptador_modelo_simulado.py       # Modelo dummy deterministico para reproducao offline
│   │   ├── fabrica_de_modelos.py              # Factory para instanciar modelo real ou simulado
│   │   └── vetorizador_compativel.py          # Embeddings compativeis com feature-hashing-bulas-1024d-v1
│   ├── cadeias/                               # Competencia 1 e parte da Competencia 2
│   │   ├── modelos_de_prompt.py               # PromptTemplate, ChatPromptTemplate e prompt PTCF + Few-Shot + CoT
│   │   ├── analisador_de_saida.py             # Output parser JSON/Pydantic com tratamento de erro e recuperacao
│   │   ├── cadeia_imperativa.py               # Composicao imperativa com @chain + invoke/batch/stream
│   │   ├── cadeia_declarativa.py              # Composicao declarativa via LCEL (|) + invoke/batch/stream
│   │   ├── cadeias_compostas.py               # Chains sequenciais e paralelas (RunnableParallel)
│   │   └── roteador_de_consultas.py           # Roteamento dinamico por intencao (LCEL + equivalencia RouterChain)
│   ├── ferramentas/                           # Competencias 2 e 4
│   │   ├── ferramentas_fixas.py               # Normalizacao de farmaco, pares canonicos e contraindicação com fonte
│   │   ├── ferramentas_semanticas.py          # Funcoes semanticas (extracao de entidades e classificacao de risco)
│   │   ├── ferramenta_api_externa.py          # Integracao real via httpx com openFDA Drug Label
│   │   ├── servico_interno_protocolo.py       # API interna HTTP em background thread (padrao Aula 07)
│   │   ├── ferramenta_consulta_sql.py         # Text-to-Query seguro (SQLite somente leitura + validacao estrita)
│   │   ├── ferramenta_busca_vetorial.py       # Recuperacao sobre indice FAISS existente (Open-Box)
│   │   └── transformador_de_consulta.py       # Reescrita de consulta / Multi-Query / documento hipotetico (correcao de RAG)
│   ├── memoria/                               # Competencia 3
│   │   ├── gerenciador_de_janela.py           # Poda de contexto (trim_messages) + sumarizacao incremental
│   │   ├── memoria_de_longo_prazo.py          # Memoria semantica e episodica por usuario com busca vetorial
│   │   ├── reconhecedor_de_intencao.py        # Reconhecimento de intencao e extracao de entidades (Pydantic)
│   │   └── repositorio_de_sessoes.py          # Repository de persistencia de historico em SQLite
│   ├── verificacao/                           # Competencia 5
│   │   ├── verificador_factual.py             # Inferencia de linguagem natural (sustentacao/contradicao/neutralidade)
│   │   └── validador_de_coerencia.py          # Guardrail de coerencia logica e autoconsistencia (Pydantic)
│   ├── observabilidade/                       # Competencias 2 e 5
│   │   └── registrador_de_execucao.py         # BaseCallbackHandler para logging estruturado, latencia e auditoria
│   └── agente/                                # Competencias 2, 3 e 5
│       ├── construtor_do_agente.py            # Agente unico integrador com create_agent + estado/memoria + verificacao
│       └── orquestrador_de_conversa.py        # Fachada de alto nivel (processar_mensagem) para CLI, Notebooks e Streamlit
├── aplicacao_streamlit.py                     # Interface web reativa (Competencia 5)
├── avaliacao/                                 # Competencia 5 (LangSmith)
│   ├── conjunto_de_dados_referencia.py        # Dataset Ground Truth (perguntas, respostas esperadas, ferramentas esperadas)
│   ├── avaliadores_langsmith.py               # intermediate_step_correctness + corretude_semantica (LLM-as-a-judge)
│   └── executar_avaliacao_langsmith.py        # Script executavel com exportacao de relatorio JSON/Markdown
├── cadernos/                                  # Notebooks executaveis cobrindo as 5 competencias em sequencia
│   ├── 01_cadeia_executavel_mvp.ipynb
│   ├── 02_agente_react_ferramentas_confiabilidade.ipynb
│   ├── 03_memoria_curto_longo_prazo_chatbot.ipynb
│   ├── 04_ferramentas_externas_sql_rag_diagnostico.ipynb
│   └── 05_agente_integrador_verificacao_langsmith.ipynb
├── testes/                                    # Testes unitarios, integracao local e integracoes reais opt-in
│   └── dubles/                                 # Dubles tipados em memoria (desde a T02)
└── scripts/
    └── inicializar_banco_de_dados.py          # Cria e popula SQLite com dados de medicamentos e interacoes
```

---

### Desacoplamento e testabilidade a partir da T02

**Fronteira.** Os blocos recebem dependências explicitamente por parâmetro e usam `typing.Protocol` em `fonte/configuracao/protocolos_de_dominio.py`. O módulo neutro usa a biblioteca padrão e os contratos internos de `contratos_de_dominio.py`. Os protocolos dependem dos tipos de domínio, e os adaptadores implementam o comportamento sem expor tipos de LangChain, FAISS, SQLite ou HTTP nessa fronteira. A configuração é carregada no ponto de entrada e repassada na montagem. A lógica de domínio fica livre de singletons ocultos e leituras diretas de `os.environ`.

| Bloco | Protocolos | Tarefa que usa ou implementa |
|---|---|---|
| APIs | `ClienteApiExternaDeBulas`, `ClienteProtocoloInterno` | T05 |
| Recuperação e consulta estruturada | `BuscadorVetorialDeBulas`, `ConsultorSqlSeguro` | T06 |
| Janela de contexto | `GerenciadorDeJanelaDeContexto` | T07, estendida na T08 |
| Sessões e memória de longo prazo | `RepositorioDeSessoes`, `RepositorioDeMemoriaDeLongoPrazo` | T08 |
| Verificação da resposta | `VerificadorFactual`, `ValidadorDeCoerencia` | T09 |

A T02 introduz o módulo de protocolos, os marcadores e os primeiros dublês tipados em `testes/dubles/`. Cada tarefa seguinte testa o próprio bloco com os demais substituídos quando necessário. Os testes da borda HTTP usam `httpx.MockTransport`. Os dublês implementam os mesmos contratos que os consumidores usam em produção.

**Montagem.** Em T07–T09, `construtor_do_agente.py` e `orquestrador_de_conversa.py` recebem as dependências por parâmetro. A T07 monta ReAct, ferramentas e poda. A T08 acrescenta repositórios e sumarização. A T09 acrescenta os verificadores. A montagem explícita mantém os mesmos blocos disponíveis para uma migração futura para LangGraph.

**Modo de teste.** No `pytest.ini`, o padrão `-m "not integracao_real"` roda as categorias `unitario` e `integracao_local`, sem rede externa ou credenciais. Cada teste real recebe `integracao_real` e um dos marcadores específicos abaixo. A preparação de credenciais, rede, índice integral e pesos fica no caminho de execução real, fora da coleta padrão. Cada comando valida apenas o serviço ou artefato indicado. A demonstração e o experimento integrados continuam sendo evidências da entrega.

| Comando opt-in | Tarefa | Alvo |
|---|---|---|
| `pytest -m opencode_go` | T02 | OpenCode Go com chamada de ferramenta |
| `pytest -m openfda` | T05 | Endpoint Drug Label |
| `pytest -m faiss_integral` | T06 | Consulta ao índice integral e aos metadados |
| `pytest -m nli_real` | T09 | Modelo NLI em português |
| `pytest -m langsmith` | T11 | Integração com o LangSmith |

## 4. Plano de execução por competência

As fases agrupam competências. A ordem de implementação está no índice de tarefas. A T06 entrega a busca usada na T07, e a T07 entrega a poda que a T08 amplia.

### Fase 0 — Fundação, Ambiente e Adaptador OpenCode Go
- Criar ambiente virtual Python 3.12 (`.venv`), `requirements.txt`, `.env.example`, `.gitignore` e `pytest.ini`.
- Implementar `AdaptadorChatOpenCodeGo` (`BaseChatModel` com `bind_tools`, `invoke`, `batch`, `stream`) + `AdaptadorModeloSimulado` (modo dummy explícito e reprodutível).
- Criar `scripts/inicializar_banco_de_dados.py` para popular o SQLite de medicamentos/interações e documentar os caminhos configuráveis do índice FAISS e da amostra portátil. O carregador é entregue na T06.

### Fase 1 — Competência 1: Chain Executável (MVP) — *6 critérios*
- Documentar no notebook `01_cadeia_executavel_mvp.ipynb`:
  - Anatomia do agente (5 pilares), classificação arquitetural (Híbrido) e espectro de maturidade agêntica (estado atual vs estado alvo).
  - Arquitetura de planejamento hierárquico (decomposição de consultas multi-fármaco) e definição de memória de curto e longo prazo.
- Implementar `PromptTemplate` e `ChatPromptTemplate`, saída estruturada JSON via `PydanticOutputParser`, interface `Runnable` (`invoke`, `batch`, `stream`), composição imperativa (`@chain`) e declarativa (LCEL `|`) com justificativa técnica da adoção de LCEL como padrão.

### Fase 2 — Competência 2: Agente ReAct, Ferramentas e Confiabilidade — *6 critérios*
- Documentar comparativo objetivo de orquestradores (LangChain vs CrewAI vs AutoGen em autonomia, abstração e modularidade) justificando LangChain.
- Implementar agente ReAct com `create_agent` + `MemorySaver` (documentando a equivalência com `initialize_agent` / `ZERO_SHOT_REACT_DESCRIPTION`).
- Implementar chains sequenciais e paralelas (`RunnableParallel`) e roteamento dinâmico de consultas (documentando equivalência com `RouterChain`).
- Integrar a API externa real **openFDA Drug Label** via `httpx` e `@tool` (function calling funcionando de fato).
- Estruturar prompt PTCF (Persona, Task, Context, Format) com few-shot e decomposição por etapas (Chain-of-Thought na terminologia da rubrica). Registrar decisões observáveis, fontes e uma justificativa curta.
- Implementar componentes de confiabilidade: parser com tratamento de erro e recuperação, poda de memória (`trim_messages`), ferramenta FAISS e `BaseCallbackHandler` para logging estruturado, com justificativa técnica no notebook `02_agente_react_ferramentas_confiabilidade.ipynb`.

### Fase 3 — Competência 3: Memória de Curto e Longo Prazo (Chatbot) — *6 critérios*
- Documentar a estratégia de memória baseada na **taxonomia CoALA** (semântica, episódica e procedural) para o domínio de bulas/pacientes.
- Documentar comparativo arquitetural de ferramentas especializadas de memória (**LangMem**, **Mem0** e **Letta/MemGPT**) e justificar a arquitetura adotada.
- Implementar gerenciamento de janela combinando *sliding window* (`trim_messages`) / sumarização com busca vetorial de longo prazo.
- Implementar chatbot conversacional com persistência de sessão (equivalência explícita com `ConversationBufferMemory`), reconhecimento de intenção e extração de entidades (medicamentos, sintomas, alergias, perfil do paciente).
- Validar com conversa real multi-turno demonstrando manutenção de contexto e decomposição de consulta complexa no notebook `03_memoria_curto_longo_prazo_chatbot.ipynb`.

### Fase 4 — Competência 4: Ferramentas Externas e RAG Existente — *5 critérios*
- Estruturar e documentar o catálogo completo de ferramentas separando:
  - **Hardcoded:** normalizador de nome de fármaco, gerador canônico de pares de medicamentos, verificador de contraindicação básica.
  - **Semânticas:** extrator de entidades clínicas e classificador de gravidade de relato.
  - **APIs:** externa real (**openFDA Drug Label** via `httpx`) + interna em background thread (protocolo clínico local).
  - **Text-to-Query:** gerador e executor de SQL seguro somente leitura sobre o banco SQLite de medicamentos/interações.
- Conectar o agente de recuperação ao **índice FAISS existente** (`piloto_jev.faiss`, 4.174 chunks) sem reconstruir a indexação.
- Executar bateria de casos difíceis, **diagnosticar pelo menos uma falha real de recuperação** inspecionando os documentos-fonte retornados (ex.: descompasso de vocabulário leigo vs técnico — *"remédio para afinar o sangue"* vs *"anticoagulante / varfarina"*) e aplicar + justificar **transformação de consulta** (reescrita clínica + Multi-Query) provando a melhora nos documentos recuperados no notebook `04_ferramentas_externas_sql_rag_diagnostico.ipynb`.

### Fase 5 — Competência 5: Agente Integrador, Verificação, Streamlit e LangSmith — *6 critérios*
- Implementar a camada de verificação embutida no agente:
  - **Consistência factual (NLI):** usar um modelo NLI real na entrega para classificar sustentação, contradição ou neutralidade frente às evidências recuperadas.
  - **Coerência lógica:** avalia ausência de contradições internas e aderência às evidências via guardrail Pydantic.
- Consolidar o **agente único integrador** reunindo RAG (FAISS) + SQL (Text-to-Query) + API externa (openFDA Drug Label) + API interna + memória de curto/longo prazo + verificação embutida (documentando a equivalência moderna de `create_agent` + estado nativo frente a `create_openai_tools_agent`, `AgentExecutor` e `RunnableWithMessageHistory`).
- Construir a interface **Streamlit** (`aplicacao_streamlit.py`) integrada ao orquestrador e à memória.
- Executar um experimento real no LangSmith para avaliar a qualidade das respostas, a trajetória das ferramentas e o comportamento da verificação factual com NLI no agente integrador. Exportar a evidência e identificar no notebook `05_agente_integrador_verificacao_langsmith.ipynb` quais resultados vieram do experimento e quais vieram dos testes locais.

### Fase 6 — Validação, Relatório Técnico PDF e Roteiro de Vídeo
- Executar a suíte `pytest` e os cinco cadernos no modo simulado. Para a entrega acadêmica, registrar separadamente a demonstração ao vivo com openFDA, a verificação com modelo NLI e o experimento real de qualidade e trajetória no LangSmith.
- Gerar o relatório técnico em formato ABNT (`nome_sobrenome_ai-agents_langchain-agents.pdf`) com arquitetura, justificativas fase a fase, tabelas de métricas da avaliação com identificação do modo de execução, resultados da verificação factual/lógica, limitações/melhorias e evidências de execução.
- Entregar o roteiro de defesa. A gravação espontânea pelo aluno, com tela e webcam, demonstra chamada real à openFDA e memória multi-turno. O aluno publica no Google Drive institucional e confere o acesso pelo link.

## 5. Rastreabilidade dos 29 critérios

A numeração abaixo segue a ordem da rubrica fornecida com o enunciado. As evidências são critérios de conclusão para a futura implementação.

| Critério | Tarefas | Evidência esperada |
|---|---|---|
| 1.1 Anatomia, arquitetura e maturidade do agente | T03 | Notebook 01 descreve os componentes do domínio, a arquitetura híbrida e a maturidade atual e pretendida |
| 1.2 Planejamento hierárquico e memória aumentada | T03 | Notebook 01 decompõe uma consulta complexa e define o papel de cada tipo de memória |
| 1.3 Templates reutilizáveis de prompt | T03 | Notebook 01 e testes executam os templates de texto e de chat |
| 1.4 Parser para saída JSON estruturada | T03 | Notebook 01 mostra saída validada, e o teste rejeita uma saída fora do contrato |
| 1.5 Runnable e composição imperativa | T03 | Notebook 01 e testes exercitam `invoke`, `batch`, `stream` e `@chain` |
| 1.6 Composição declarativa e justificativa | T03 | Notebook 01 compara LCEL à composição imperativa e fundamenta a escolha |
| 2.1 Comparação de orquestradores | T07 | Notebook 02 compara autonomia, abstração e modularidade e justifica LangChain |
| 2.2 ReAct com ferramentas e memória básica | T07 | Notebook 02 demonstra o ciclo de ferramentas e a memória em `create_agent` com checkpoint, documentando equivalência a `initialize_agent` |
| 2.3 Composição e roteamento dinâmico | T04, T07 | Notebook 02 e testes demonstram composição sequencial e paralela e seleção de rota por LCEL, com equivalência a `RouterChain` |
| 2.4 API externa real via function calling | T05, T07, T12 | Trajetória registrada no notebook 02 ou na demonstração mostra o agente fazendo uma chamada real à openFDA e lendo o retorno |
| 2.5 PTCF, few-shot e decomposição | T04, T07 | Notebook 02 mostra prompt, exemplos e decisões observáveis em uma consulta ambígua |
| 2.6 Confiabilidade e justificativa | T04, T06, T07 | Notebook 02 demonstra erro de parsing tratado, poda, FAISS e callbacks, com razões para a escolha |
| 3.1 Memória curta e longa segundo CoALA | T08 | Notebook 03 descreve janela de sessão e as memórias semântica, episódica e procedural |
| 3.2 Janela de contexto com busca vetorial | T07, T08 | Notebook 03 e testes demonstram poda, sumarização e recuperação de memória de uma sessão anterior |
| 3.3 Comparação de ferramentas de memória | T08 | Notebook 03 compara pelo menos duas soluções por arquitetura e caso de uso |
| 3.4 Chatbot com memória de sessão | T08 | Notebook 03 demonstra o estado de conversa como equivalente moderno a `ConversationBufferMemory` |
| 3.5 Intenção e entidades | T08 | Uma interação no notebook 03 mostra a intenção e as entidades extraídas |
| 3.6 Conversa real multi-turno | T08, T12 | Interação executada mostra a decomposição de uma consulta e o uso de informação de turno anterior |
| 4.1 Ferramentas fixas e semânticas | T05, T06 | Catálogo e exemplos no notebook 04 mostram a diferença de comportamento |
| 4.2 APIs internas e externas | T05, T06 | Notebook 04 descreve o papel da API openFDA e do serviço interno e demonstra as chamadas conforme o modo |
| 4.3 Text-to-Query | T06 | Notebook 04 mostra pergunta, consulta autorizada e retorno estruturado |
| 4.4 Recuperação com FAISS existente | T06 | Notebook 04 identifica o índice integral reutilizado e exibe documentos-fonte recuperados |
| 4.5 Falha real de recuperação e correção | T06 | Notebook 04 mostra documentos e relevância antes e depois da transformação, com diagnóstico justificado |
| 5.1 Consistência factual e coerência lógica | T09, T11 | Notebook 05 e experimento real mostram resultados do modelo NLI e da coerência no fluxo do agente |
| 5.2 Agente único com ferramentas integradas | T09, T11 | Trajetória de uma consulta com pelo menos duas categorias de ferramentas no mesmo executor |
| 5.3 Executor do agente | T09, T11 | Notebook 05 documenta a equivalência de `create_agent` e sua invocação direta frente a `create_openai_tools_agent` e `AgentExecutor` |
| 5.4 Histórico integrado ao agente | T08, T09, T11 | Notebook 05 demonstra retomada de contexto e documenta estado de sessão como equivalente a `RunnableWithMessageHistory` |
| 5.5 Interface Streamlit | T10 | Interface integrada responde em múltiplos turnos, e `AppTest` cobre o fluxo |
| 5.6 Qualidade e trajetória no LangSmith | T11, T12 | Experimento real identificado, métricas exportadas e conclusões registradas no notebook 05 e no PDF |
