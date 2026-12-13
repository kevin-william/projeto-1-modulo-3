# T07 - Agente ReAct com ferramentas reais, confiabilidade e caderno da Competência 2

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T04`, `T05`, `T06`
> **Commit único:** `feat(agente): construir agente react com ferramentas, memoria e confiabilidade`

## 1. Por que

Esta tarefa fecha integralmente a **Competência 2 (6 critérios da rubrica)** ao montar o primeiro agente ReAct funcional (`create_agent` + `MemorySaver`, documentando a equivalência moderna de `initialize_agent` / `ZERO_SHOT_REACT_DESCRIPTION`) equipado com o prompt PTCF + Few-Shot + CoT, API externa real (OpenFDA), busca semântica FAISS e `BaseCallbackHandler`, demonstrado ponta a ponta no notebook `02_agente_react_ferramentas_confiabilidade.ipynb` junto ao comparativo objetivo de orquestradores.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
### Fase 2 — Competência 2: Agente ReAct, Ferramentas e Confiabilidade — *6 critérios*
- Documentar comparativo objetivo de orquestradores (LangChain vs CrewAI vs AutoGen em autonomia, abstração e modularidade) justificando LangChain.
- Implementar agente ReAct com `create_agent` + `MemorySaver` (documentando a equivalência com `initialize_agent` / `ZERO_SHOT_REACT_DESCRIPTION`).
- Implementar chains sequenciais e paralelas (`RunnableParallel`) e roteamento dinâmico de consultas (documentando equivalência com `RouterChain`).
- Integrar a API externa real **openFDA Drug Label** via `httpx` e `@tool` (function calling funcionando de fato).
- Estruturar prompt PTCF (Persona, Task, Context, Format) com few-shot e decomposição por etapas (Chain-of-Thought na terminologia da rubrica). Registrar decisões observáveis, fontes e uma justificativa curta.
- Implementar componentes de confiabilidade: parser com tratamento de erro e recuperação, poda de memória (`trim_messages`), ferramenta FAISS e `BaseCallbackHandler` para logging estruturado, com justificativa técnica no notebook `02_agente_react_ferramentas_confiabilidade.ipynb`.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `fonte/agente/__init__.py` | Criar |
| Produção | `fonte/agente/construtor_do_agente.py` | Criar |
| Produção | `fonte/memoria/gerenciador_de_janela.py` | Criar (poda básica) |
| Produção | `fonte/memoria/__init__.py` | Criar |
| Documentação/Notebook | `cadernos/02_agente_react_ferramentas_confiabilidade.ipynb` | Criar |
| Teste | `testes/test_agente_react.py` | Criar |

## 4. Como implementar

1. Implementar `fonte/agente/construtor_do_agente.py` com funções atômicas para construir o agente ReAct usando `create_agent` (`langchain.agents`) + `MemorySaver` (`langgraph.checkpoint.memory`), recebendo o modelo da `FabricaDeModelos`, o prompt PTCF de `modelos_de_prompt.py`, a lista de ferramentas (`@tool`) e o `RegistradorDeExecucaoDoAgente`.
2. Integrar `trim_messages` antes de chamar o modelo, preservando mensagens de sistema e pares de chamadas e resultados de ferramentas. Expor a execução com `thread_id`, rastrear chamadas e limitar o número de passos e tentativas do agente.
3. Criar `cadernos/02_agente_react_ferramentas_confiabilidade.ipynb` contendo:
   - tabela comparativa objetiva de orquestradores (LangChain vs CrewAI vs AutoGen por autonomia, abstração e modularidade) e justificativa da escolha;
   - explicação da equivalência moderna `create_agent` + `MemorySaver` vs `initialize_agent` (`ZERO_SHOT_REACT_DESCRIPTION`) e roteamento LCEL vs `RouterChain` (conforme diretriz da Aula 08);
   - demonstração das chains compostas, roteador dinâmico, prompt PTCF + Few-Shot + CoT, parser com tratamento de erro, poda de contexto, ferramenta FAISS, API externa OpenFDA e callbacks com justificativa técnica.

Montar o ReAct em `construtor_do_agente.py` com modelo, ferramentas, callbacks e `GerenciadorDeJanelaDeContexto` recebidos explicitamente. Exercitar montagem, poda e ciclo de ferramentas usando dublês tipados para as fontes.

## 5. Testes no mesmo commit

- **Cenário positivo:** o agente ReAct decide acionar ferramenta(s) no ciclo *Thought -> Action -> Observation* em modo simulado, registra eventos no `RegistradorDeExecucaoDoAgente` e mantém contexto básico via `thread_id` no `MemorySaver`.
- **Cenário negativo/fronteira:** erro em uma ferramenta retorna mensagem controlada ao modelo sem derrubar o executor; `thread_id` distintos mantêm isolamento de contexto.
- **Cenário de regressão:** uma conversa acima do limite preserva os pares de mensagens de ferramenta e o agente encerra de forma controlada ao atingir o limite de passos. A suíte anterior continua verde.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_agente_react.py -v
.\.venv\Scripts\python.exe -m pytest -v
```

## 7. Gates e fora de escopo

- **Gate:** `T04`, `T05` e `T06` concluídas.
- **Fora de escopo:** memória de longo prazo CoALA e reconhecimento de intenção (`T08`), verificação factual NLI/coerência e consolidação final (`T09`).
- **Preservar:** ferramentas de `T05` e `T06` sem alteração de contratos públicos.

## 8. Critérios de Aceitação (DoD)

- [x] ReAct, `MemorySaver`, callbacks, poda de contexto e limite de execução integrados e exercitados no fluxo normal.
- [x] Notebook `02_agente_react_ferramentas_confiabilidade.ipynb` cobre os seis critérios da Competência 2. Registrar a trajetória de uma chamada real à openFDA feita pelo agente, além da execução simulada reproduzível.
- [x] Testes automatizados escritos e passando
- [x] A montagem roda com dependências injetadas e os testes do agente não exigem as fontes reais.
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
| Validação do usuário | Pendente |

**Progresso geral:** 100%
