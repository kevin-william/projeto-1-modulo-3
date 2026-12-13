# T04 - Cadeias compostas, roteamento dinâmico, prompt PTCF e callbacks

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T03`
> **Commit único:** `feat(cadeias): adicionar composicao paralela, roteador dinamico, ptcf e callbacks`

## 1. Por que

Antes de acoplar ferramentas ao agente ReAct, é necessário construir os blocos de composição avançada e confiabilidade exigidos na Competência 2: chains sequenciais e paralelas (`RunnableParallel`), roteamento dinâmico por intenção (equivalente moderno ao `RouterChain`), prompt de sistema estruturado com **PTCF + Few-Shot + Chain-of-Thought**, parser estruturado com tratamento de erro e recuperação, e `BaseCallbackHandler` para auditoria e logging de execuções.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
- Implementar chains sequenciais e paralelas (`RunnableParallel`) e roteamento dinâmico de consultas (documentando equivalência com `RouterChain`).
- Integrar a API externa real **openFDA Drug Label** via `httpx` e `@tool` (function calling funcionando de fato).
- Estruturar prompt PTCF (Persona, Task, Context, Format) com few-shot e decomposição por etapas (Chain-of-Thought na terminologia da rubrica). Registrar decisões observáveis, fontes e uma justificativa curta.
- Implementar componentes de confiabilidade: parser com tratamento de erro e recuperação, poda de memória (`trim_messages`), ferramenta FAISS e `BaseCallbackHandler` para logging estruturado, com justificativa técnica no notebook `02_agente_react_ferramentas_confiabilidade.ipynb`.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `fonte/cadeias/modelos_de_prompt.py` | Modificar (adicionar prompt PTCF + Few-Shot + Chain-of-Thought) |
| Produção | `fonte/cadeias/analisador_de_saida.py` | Modificar (adicionar tratamento de `OutputParserException` e recuperação) |
| Produção | `fonte/cadeias/cadeias_compostas.py` | Criar (chains sequenciais e `RunnableParallel`) |
| Produção | `fonte/cadeias/roteador_de_consultas.py` | Criar (roteamento dinâmico LCEL + equivalência `RouterChain`) |
| Produção | `fonte/observabilidade/__init__.py` | Criar |
| Produção | `fonte/observabilidade/registrador_de_execucao.py` | Criar (`BaseCallbackHandler`) |
| Teste | `testes/test_roteamento_e_confiabilidade.py` | Criar |

## 4. Como implementar

1. Montar o prompt PTCF com persona de assistente informativo, fontes autorizadas, formato estruturado e exemplos few-shot. Aplicar decomposição por etapas a casos ambíguos e retornar apenas uma justificativa curta com evidências e decisões observáveis.
2. Capturar `OutputParserException`, permitir uma tentativa de recuperação e revalidar a saída no Pydantic. Se continuar inválida, devolver erro tipado de análise indisponível.
3. Implementar `fonte/cadeias/cadeias_compostas.py` com pipeline sequencial (triagem -> análise) e paralelo (`RunnableParallel` executando simultaneamente resumo clínico e extração de alertas de segurança).
4. Implementar `fonte/cadeias/roteador_de_consultas.py` usando `RunnableLambda` / roteamento condicional LCEL direcionando consultas entre rotas de domínio (`interacao_medicamentosa`, `posologia_e_bula`, `advertencias_em_bula`, `consulta_geral`).
5. Registrar por execução e sessão os eventos de início e fim, ferramenta, latência e tipo de falha. Sanitizar os eventos antes de gravar logs ou expor dados à interface. Usar apenas dados sintéticos nas demonstrações, nos traces remotos e nos testes.

Injetar o modelo e os callbacks exigidos pelas chains e pelo roteador. Exercitar os blocos sem inicializar um provedor externo.

## 5. Testes no mesmo commit

- **Cenário positivo:** `RunnableParallel` retorna ambas as ramificações; `RoteadorDeConsultas` seleciona a rota correta para cada intenção; `RegistradorDeExecucaoDoAgente` captura eventos de LLM e latência; prompt PTCF contém todas as seções obrigatórias e exemplos few-shot.
- **Cenário negativo/fronteira:** `AnalisadorDeSaidaComRecuperacao` recupera JSON envolto em blocos Markdown ou texto extra e falha com diagnóstico estruturado quando irrecuperável.
- **Cenário de regressão:** testes de `T03` continuam passando sem quebra nas assinaturas existentes.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_roteamento_e_confiabilidade.py -v
.\.venv\Scripts\python.exe -m pytest -v
```

## 7. Gates e fora de escopo

- **Gate:** `T03` concluída.
- **Fora de escopo:** API externa (`T05`), FAISS (`T06`), montagem do agente ReAct e notebook `02` (`T07`).
- **Preservar:** comportamento das cadeias MVP de `T03`.

## 8. Critérios de Aceitação (DoD)

- [x] Testes confirmam PTCF, exemplos few-shot, rotas previstas, recuperação limitada do parser e ausência de segredos nos eventos registrados.
- [x] Testes automatizados escritos e passando
- [x] Roteador, parser e callbacks podem ser exercitados separadamente na suíte offline.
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
