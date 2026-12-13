# T11 - Avaliação sistemática de qualidade e trajetória no LangSmith

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T09`
> **Commit único:** `feat(avaliacao): implementar avaliacao de qualidade e trajetoria no langsmith`

## 1. Por que

A Competência 5 e o entregável 3 exigem avaliação sistemática do agente integrador no **LangSmith**, medindo tanto a **qualidade semântica das respostas** (*LLM-as-a-judge*) quanto a **trajetória de chamadas de ferramentas** (`intermediate_step_correctness`), além da validação do mecanismo de verificação de respostas, com evidências documentadas no notebook `05_agente_integrador_verificacao_langsmith.ipynb`.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **1. Visão Geral do Sistema e Decisões Arquiteturais**:

<!-- PLAN_EXCERPT_START -->
````text
| **Observabilidade e Avaliação** | **Callbacks personalizados** (`BaseCallbackHandler`) + **LangSmith** (`LANGSMITH_TRACING`, dataset Ground Truth, avaliador de trajetória `intermediate_step_correctness` e avaliador semântico *LLM-as-a-judge*) + exportação dos resultados para o relatório. | Competências 2 e 5 + Aulas 04, 07 e 08. |
````
<!-- PLAN_EXCERPT_END -->

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
- Executar um experimento real no LangSmith para avaliar a qualidade das respostas, a trajetória das ferramentas e o comportamento da verificação factual com NLI no agente integrador. Exportar a evidência e identificar no notebook `05_agente_integrador_verificacao_langsmith.ipynb` quais resultados vieram do experimento e quais vieram dos testes locais.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `avaliacao/__init__.py` | Criar |
| Produção | `avaliacao/conjunto_de_dados_referencia.py` | Criar |
| Produção | `avaliacao/avaliadores_langsmith.py` | Criar |
| Produção | `avaliacao/executar_avaliacao_langsmith.py` | Criar |
| Documentação/Notebook | `cadernos/05_agente_integrador_verificacao_langsmith.ipynb` | Criar |
| Teste | `testes/test_avaliacao_langsmith.py` | Criar |

## 4. Como implementar

1. Criar `avaliacao/conjunto_de_dados_referencia.py` definindo o conjunto Ground Truth de casos de teste cobrindo:
   - consulta vetorial em bulas (FAISS);
   - consulta estruturada em banco SQLite (Text-to-Query);
   - consulta a advertências de bula na API externa (openFDA);
   - consulta combinada multi-ferramenta;
   - validação do mecanismo de verificação factual (casos sustentados e casos com risco de contradição).
   Cada exemplo inclui identificador, entrada sintética, resposta e fontes de referência, ferramentas esperadas com ordem quando relevante, e estados esperados de verificação factual e coerência.
2. Criar `avaliacao/avaliadores_langsmith.py` implementando:
   - `avaliar_trajetoria_de_ferramentas` (compatível com assinatura `run, example` do `langsmith.evaluation.evaluate`, calculando `intermediate_step_correctness`);
   - `avaliar_corretude_semantica` com instruções de avaliação versionadas, escala, justificativa e identificação do juiz. Usar juiz determinístico para validar a infraestrutura offline. Registrar as métricas desse teste separadamente das métricas de um juiz real.
   - `avaliar_verificacao_factual` (confirma que o selo NLI/coerência foi emitido e condiz com a expectativa do caso).
3. Criar `avaliacao/executar_avaliacao_langsmith.py` suportando:
   - execução remota com `LANGSMITH_API_KEY`, reutilizando o conjunto de dados por versão e criando um experimento por execução. Publicar somente casos sintéticos e eventos sanitizados.
   - execução local sem credenciais, com exportação JSON em `saida/relatorio_avaliacao_langsmith.json`. Registrar modo, versão do conjunto, versão do sistema, avaliadores, resultados por caso e agregados.
4. Criar `cadernos/05_agente_integrador_verificacao_langsmith.ipynb` reunindo a demonstração do agente integrador único, a equivalência moderna frente a `create_openai_tools_agent`/`AgentExecutor`/`RunnableWithMessageHistory`, a verificação factual/lógica em ação e a análise do experimento real no LangSmith e dos resultados locais identificados por modo.

Rodar a avaliação local com as dependências simuladas recebidas explicitamente. Marcar a validação do cliente LangSmith com `integracao_real` e `langsmith`, isolando os demais serviços nesse teste. Registrar separadamente o experimento real da entrega, com o agente integrador e o NLI em execução.

## 5. Testes no mesmo commit

- **Cenário positivo:** `avaliar_trajetoria_de_ferramentas` atribui pontuação máxima quando as ferramentas esperadas são acionadas; `avaliar_corretude_semantica` e `executar_avaliacao_local` produzem relatório estruturado em JSON com métricas agregadas.
- **Cenário negativo/fronteira:** trajetória ausente ou com ferramenta errada recebe pontuação reduzida e diagnóstico explícito; ausência de `LANGSMITH_API_KEY` no modo remoto levanta erro orientativo claro.
- **Cenário de regressão:** toda a suíte `pytest` permanece verde.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_avaliacao_langsmith.py -v
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith --modo-local
.\.venv\Scripts\python.exe -m pytest -m langsmith
```

## 7. Gates e fora de escopo

- **Pré-requisitos remotos:** rede e `LANGSMITH_API_KEY` para publicação. `OPENCODE_GO_API_KEY` é exigida quando o agente ou o juiz usar o OpenCode Go. O aceite da T11 exige o identificador do experimento real, a exportação das métricas e os resultados por caso. A execução local valida o modo simulado.
- **Fora de escopo:** geração do relatório técnico PDF final (`T12`).
- **Preservar:** `OrquestradorDeConversa` de `T09` sem lógica específica de teste dentro do agente.

## 8. Critérios de Aceitação (DoD)

- [x] Conjunto versionado e avaliadores exercitam qualidade, trajetória e verificação. O relatório local distingue resultados simulados, execução real e falhas de integração.
- [x] Notebook `05_agente_integrador_verificacao_langsmith.ipynb` completo e executável
- [x] Testes automatizados escritos e passando
- [x] A avaliação local padrão passa sem rede externa.
- [x] O marcador `langsmith` validou a integração hospedada no dataset de teste. O experimento acadêmico [agente-bulas-avaliacao-353d36e5](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/datasets/b214ae4c-f794-4c5e-b7a4-27d990301bb0/compare?selectedSessions=f509b45b-aef2-4437-8f68-6f9613234966) publicou os seis casos no dataset canônico.
- [x] Consistência documental verificada com `python docs/validar_plano.py` na cópia de trabalho do planejamento
- [x] Checklist `guia-padrao-projeto` concluído
- [x] Um commit criado com a mensagem planejada

---
## Status de Implementação da Tarefa

| Item | Status |
|---|---|
| Implementação | Concluída |
| Testes | Concluída |
| Documentação | Concluída |
| Validação do usuário | Experimento remoto confirmado no Workspace 1 |

**Progresso geral:** 100%
