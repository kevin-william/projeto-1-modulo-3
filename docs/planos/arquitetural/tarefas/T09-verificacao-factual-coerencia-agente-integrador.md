# T09 - Verificação factual (NLI), coerência lógica e agente integrador único

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** - | **Previsão de término:** - | **Término real:** -
> **Responsável:** A definir
> **Dependências:** `T05`, `T06`, `T08`
> **Commit único:** `feat(verificacao): integrar verificacao factual nli e coerencia logica ao agente unico`

## 1. Por que

Esta tarefa consolida o **agente integrador único** da Competência 5 (unindo busca vetorial FAISS, Text-to-SQL seguro, API externa openFDA Drug Label, serviço interno HTTP e memória de curto/longo prazo sob um mesmo executor) e incorpora **dentro do próprio fluxo do agente** a camada de verificação de consistência factual (inferência de linguagem natural: sustentação, contradição ou neutralidade) e coerência lógica (guardrail Pydantic).

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **1. Visão Geral do Sistema e Decisões Arquiteturais**:

<!-- PLAN_EXCERPT_START -->
````text
| **Verificação Embutida** | Classificar cada afirmação clínica frente às fontes e verificar coerência antes de exibir a resposta. Devolver uma limitação diante de evidência insuficiente, conflito ou falha e gravar como episódio verificado somente após aprovação. | Competência 5 + Aula 07. |
````
<!-- PLAN_EXCERPT_END -->

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
### Fase 5 — Competência 5: Agente Integrador, Verificação, Streamlit e LangSmith — *6 critérios*
- Implementar a camada de verificação embutida no agente:
  - **Consistência factual (NLI):** usar um modelo NLI real na entrega para classificar sustentação, contradição ou neutralidade frente às evidências recuperadas.
  - **Coerência lógica:** avalia ausência de contradições internas e aderência às evidências via guardrail Pydantic.
- Consolidar o **agente único integrador** reunindo RAG (FAISS) + SQL (Text-to-Query) + API externa (openFDA Drug Label) + API interna + memória de curto/longo prazo + verificação embutida (documentando a equivalência moderna de `create_agent` + estado nativo frente a `create_openai_tools_agent`, `AgentExecutor` e `RunnableWithMessageHistory`).
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `fonte/verificacao/__init__.py` | Criar |
| Produção | `fonte/verificacao/verificador_factual.py` | Criar |
| Produção | `fonte/verificacao/validador_de_coerencia.py` | Criar |
| Produção | `fonte/agente/construtor_do_agente.py` | Modificar (consolidar todas as ferramentas no agente único) |
| Produção | `fonte/agente/orquestrador_de_conversa.py` | Modificar (embutir verificação factual + coerência no retorno de cada turno) |
| Teste | `testes/test_verificacao_e_integracao.py` | Criar |

## 4. Como implementar

1. Implementar `VerificadorFactualPorInferencia` em `fonte/verificacao/verificador_factual.py` usando padrão `Strategy`:
   - estratégia da entrega acadêmica via modelo NLI multilíngue, com `mDeBERTa-v3-base-mnli-xnli` como candidato. Na T09, registrar o repositório, a revisão dos pesos e as dependências e verificar sustentação, contradição e neutralidade em exemplos de referência em português. Se o candidato falhar, registrar os casos e pedir aprovação antes de selecionar outro modelo.
   - substituto determinístico para a suíte em modo simulado, com resultados de sustentação, contradição e neutralidade a partir das evidências fornecidas. Uma falha no verificador configurado produz estado de indisponibilidade.
2. Implementar `ValidadorDeCoerenciaLogica` em `fonte/verificacao/validador_de_coerencia.py` checando ausência de contradições internas (ex.: afirmar "não há interação" e "risco grave de sangramento" na mesma resposta), coerência direcional e presença de aviso clínico quando houver contradição detectada, retornando `ResultadoDeCoerenciaLogica`.
3. Atualizar `fonte/agente/construtor_do_agente.py` para registrar sob o mesmo executor todas as categorias de ferramentas (`ferramentas_fixas`, `ferramentas_semanticas`, `ferramenta_api_externa`, `servico_interno_protocolo`, `ferramenta_consulta_sql`, `ferramenta_busca_vetorial`).
4. Verificar cada afirmação clínica contra as fontes recuperadas e aplicar coerência lógica antes da exibição. Expor a resposta completa quando as afirmações clínicas estiverem sustentadas e coerentes. Em caso de neutralidade, contradição, ausência ou conflito de fontes, ou verificador indisponível, retornar uma mensagem de limitação com o estado correspondente. Persistir o turno conforme a T08 e promover a episódio verificado somente quando ambas as verificações forem aprovadas.

Injetar `VerificadorFactual` e `ValidadorDeCoerencia` no orquestrador. Usar dublês tipados para testar separadamente os resultados de verificação e a decisão de exibição. Marcar o teste em português com os pesos reais com `integracao_real` e `nli_real`.

## 5. Testes no mesmo commit

- **Cenário positivo:** resposta sustentada por trecho de bula recebe classificação `sustentacao` e coerência aprovada; agente integrador aciona múltiplas categorias de ferramentas (FAISS + SQL + API) em um único executor.
- **Cenário negativo/fronteira:** cobrir contradição factual ou interna, neutralidade, mistura de afirmações sustentadas e contraditórias, ausência ou conflito de fontes e falha do verificador. Testar que esses estados retornam mensagem de limitação sem promover o episódio.
- **Cenário de regressão:** toda a suíte de `T01` a `T08` permanece verde.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_verificacao_e_integracao.py -v
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pytest -m nli_real
```

## 7. Gates e fora de escopo

- **Pré-requisito para NLI local:** dependências e revisão dos pesos disponíveis para o modelo configurado. O modelo NLI real é exigido na entrega acadêmica. A estratégia determinística é usada exclusivamente no modo simulado.
- **Fora de escopo:** interface Streamlit (`T10`) e avaliação no LangSmith (`T11`).
- **Preservar:** contratos de memória de `T08` e ferramentas de `T05`/`T06`.

## 8. Critérios de Aceitação (DoD)

- [x] Modelo NLI real e verificador de coerência integrados e demonstrados em português, com identificação da revisão do modelo e exemplos de sustentação, contradição e neutralidade
- [x] Agente único consolidando FAISS + SQL + API externa + API interna + memória
- [x] Os testes cobrem a decisão de exibição e de persistência para cada estado da verificação, inclusive falha e evidência insuficiente.
- [x] O fluxo pode ser testado com ambos os verificadores substituídos. A seleção `nli_real` executa o modelo candidato em português.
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

A gravação do turno inclui a memória pendente no SQLite. A retentativa promove o episódio ou o fato pendente sem chamar o agente novamente. O teste real executa a revisão fixada do mDeBERTa em português.
