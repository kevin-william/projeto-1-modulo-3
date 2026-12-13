# T05 - Ferramentas fixas, semânticas, API externa openFDA Drug Label e serviço interno

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T02`, `T04`
> **Commit único:** `feat(ferramentas): integrar ferramentas fixas, semanticas, api externa e servico interno`

## 1. Por que

As Competências 2 e 4 exigem ferramentas rigorosamente estruturadas, distinguindo funções **hardcoded** (lógica determinística fixa) de funções **semânticas** (dependentes de interpretação do modelo), além de integração real com pelo menos uma **API externa** via function calling (`httpx`) e uma **API interna** em background thread (padrão da Aula 07). Agrupar essas quatro famílias de ferramentas em um commit atômico permite testá-las de forma isolada antes de acoplá-las ao agente ReAct.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **1. Visão Geral do Sistema e Decisões Arquiteturais**:

<!-- PLAN_EXCERPT_START -->
````text
| **API Externa Real + Serviço Interno** | **API externa real pública (sem custo de chave):** **openFDA Drug Label** via `httpx` para consultar advertências, contraindicações e reações adversas descritas nas bulas dos EUA. **API interna em background thread** (HTTP local, padrão Aula 07) para protocolo clínico de severidade de interações. | Competências 2 e 4 + Aulas 03 e 07. |
````
<!-- PLAN_EXCERPT_END -->

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
- Estruturar e documentar o catálogo completo de ferramentas separando:
  - **Hardcoded:** normalizador de nome de fármaco, gerador canônico de pares de medicamentos, verificador de contraindicação básica.
  - **Semânticas:** extrator de entidades clínicas e classificador de gravidade de relato.
  - **APIs:** externa real (**openFDA Drug Label** via `httpx`) + interna em background thread (protocolo clínico local).
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `fonte/ferramentas/__init__.py` | Criar |
| Produção | `fonte/ferramentas/ferramentas_fixas.py` | Criar |
| Produção | `fonte/ferramentas/ferramentas_semanticas.py` | Criar |
| Produção | `fonte/ferramentas/ferramenta_api_externa.py` | Criar |
| Produção | `fonte/ferramentas/servico_interno_protocolo.py` | Criar |
| Teste | `testes/test_ferramentas_e_apis.py` | Criar |

## 4. Como implementar

1. Em `fonte/ferramentas/ferramentas_fixas.py`, implementar ferramentas `@tool` determinísticas (hardcoded): `normalizar_nome_de_medicamento`, `gerar_pares_canonicos_de_medicamentos` (evitando duplicidade A/B e B/A) e `verificar_contraindicacao_basica`.
2. Em `fonte/ferramentas/ferramentas_semanticas.py`, implementar ferramentas `@tool` semânticas apoiadas no modelo injetado pela `FabricaDeModelos`: `extrair_entidades_clinicas_do_relato` e `classificar_gravidade_do_relato_clinico`.
3. Implementar `consultar_bula_openfda` com `httpx` sobre `https://api.fda.gov/drug/label.json`, mapeamento de nomes em português e modo simulado explícito. Devolver seção consultada, identificador e data da bula quando disponíveis. A consulta recebe somente o nome do medicamento. Restringir a integração pública a este endpoint.
4. Expor o protocolo interno via HTTP em loopback, com porta configurável, encerramento explícito e regras de severidade com proveniência. Tratar regra ausente como informação insuficiente. A ferramenta `consultar_protocolo_clinico_interno` usa `httpx`.
5. Garantir docstrings semânticas claras em todas as `@tool` (nome, descrição, argumentos tipados e categoria documentada).

Adaptar openFDA e o serviço interno aos protocolos `ClienteApiExternaDeBulas` e `ClienteProtocoloInterno`. As ferramentas recebem os clientes por parâmetro. Usar dublês tipados nos consumidores e `httpx.MockTransport` no teste da borda HTTP. O teste real do Drug Label recebe `integracao_real` e `openfda` e consulta somente essa integração.

## 5. Testes no mesmo commit

- **Cenário positivo:** ferramentas determinísticas e semânticas funcionam com o modelo simulado, `consultar_bula_openfda` preserva a fonte via `httpx.MockTransport` e o serviço HTTP responde em porta efêmera e encerra de forma verificável.
- **Cenário negativo/fronteira:** menos de dois medicamentos gera lista vazia de pares. A API distingue ausência confirmada pelo provedor de timeout, limitação de taxa, erro do servidor ou resposta inválida.
- **Cenário de regressão:** par `(varfarina, ibuprofeno)` e `(ibuprofeno, varfarina)` geram a mesma chave canônica.
- Testes automatizados de OpenFDA usam `httpx.MockTransport` (sem dependência de rede no `pytest`); serviço interno testa HTTP real em `localhost`.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_ferramentas_e_apis.py -v
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pytest -m openfda
```

## 7. Gates e fora de escopo

- **Gate externo (para validação ao vivo):** acesso à internet para `https://api.fda.gov/drug/label.json` no momento da demonstração. Os cadernos podem executar em modo simulado.
- **Fora de escopo:** Text-to-SQL e FAISS (`T06`), integração no agente ReAct (`T07`).
- **Preservar:** adaptadores de `T02` e prompts de `T04`.

## 8. Critérios de Aceitação (DoD)

- [x] Ferramentas fixas, semânticas, openFDA e HTTP interno usam `@tool` e têm testes de resultado, ausência e indisponibilidade.
- [x] Testes automatizados escritos e passando (com encerramento limpo do servidor em thread)
- [x] Clientes substituíveis nos testes de ferramentas. O marcador `openfda` seleciona a validação real separada.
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
