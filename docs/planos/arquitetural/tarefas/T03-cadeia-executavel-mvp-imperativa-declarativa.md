# T03 - Cadeia executável MVP (templates, JSON, Runnable, `@chain` e LCEL)

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T01`, `T02`
> **Commit único:** `feat(cadeias): implementar cadeia mvp imperativa e declarativa com saida json`

## 1. Por que

Esta tarefa entrega de ponta a ponta a **Competência 1 (6 critérios da rubrica)**: a primeira chain executável do domínio de bulas médicas e interações medicamentosas, com templates reutilizáveis (`PromptTemplate` e `ChatPromptTemplate`), saída estruturada em JSON via `PydanticOutputParser`, uso consistente da interface `Runnable` (`invoke`, `batch`, `stream`) e implementação nos dois estilos (imperativo `@chain` e declarativo LCEL `|`), acompanhada do caderno executável com a documentação arquitetural da Fase 1.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
### Fase 1 — Competência 1: Chain Executável (MVP) — *6 critérios*
- Documentar no notebook `01_cadeia_executavel_mvp.ipynb`:
  - Anatomia do agente (5 pilares), classificação arquitetural (Híbrido) e espectro de maturidade agêntica (estado atual vs estado alvo).
  - Arquitetura de planejamento hierárquico (decomposição de consultas multi-fármaco) e definição de memória de curto e longo prazo.
- Implementar `PromptTemplate` e `ChatPromptTemplate`, saída estruturada JSON via `PydanticOutputParser`, interface `Runnable` (`invoke`, `batch`, `stream`), composição imperativa (`@chain`) e declarativa (LCEL `|`) com justificativa técnica da adoção de LCEL como padrão.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `fonte/cadeias/__init__.py` | Criar |
| Produção | `fonte/cadeias/modelos_de_prompt.py` | Criar |
| Produção | `fonte/cadeias/analisador_de_saida.py` | Criar |
| Produção | `fonte/cadeias/cadeia_imperativa.py` | Criar |
| Produção | `fonte/cadeias/cadeia_declarativa.py` | Criar |
| Documentação/Notebook | `cadernos/01_cadeia_executavel_mvp.ipynb` | Criar |
| Teste | `testes/test_cadeia_mvp.py` | Criar |

## 4. Como implementar

1. Em `fonte/cadeias/modelos_de_prompt.py`, criar funções atômicas que constroem um `PromptTemplate` reutilizável (texto simples para triagem de consulta de bula) e um `ChatPromptTemplate` (mensagens `system` e `human` com instruções de formato JSON).
2. Em `fonte/cadeias/analisador_de_saida.py`, encapsular `PydanticOutputParser` ligado ao contrato `AnaliseDeInteracaoEstruturada` (`fonte/configuracao/contratos_de_dominio.py`).
3. Em `fonte/cadeias/cadeia_imperativa.py`, implementar a composição imperativa decorada com `@chain`, expondo execução via `invoke`, `batch` e `stream`.
4. Implementar a versão declarativa via LCEL (`prompt | modelo | analisador`) e validar a equivalência de saída estruturada com a versão imperativa. O contrato de `stream` da cadeia pode entregar um resultado estruturado completo ao fim do processamento.
5. Criar o notebook `cadernos/01_cadeia_executavel_mvp.ipynb` contendo:
   - Anatomia do agente em 5 pilares (LLM, prompt de sistema, memória, ferramentas, base de conhecimento) para o domínio de bulas;
   - Classificação arquitetural (Híbrido) e espectro de maturidade agêntica (atual -> alvo);
   - Esboço de planejamento hierárquico (decomposição de listas de medicamentos em pares, consulta a fontes e verificação) e definição arquitetural de memória de curto e longo prazo;
   - Execução lado a lado da cadeia imperativa e declarativa (`invoke`, `batch`, `stream`) com justificativa técnica pela adoção de LCEL como padrão.

Receber o modelo por parâmetro nas duas composições e usar o modo simulado nos testes padrão. Montar a fábrica e carregar configuração no ponto de entrada do caderno.

## 5. Testes no mesmo commit

- **Cenário positivo:** `cadeia_imperativa` e `cadeia_declarativa` produzem instância válida de `AnaliseDeInteracaoEstruturada` via `invoke` e `batch`, e emitem saída via `stream` usando `AdaptadorModeloSimulado`.
- **Cenário negativo/fronteira:** entrada ausente de campos esperados no `ChatPromptTemplate` levanta `KeyError` explícito; JSON malformado levanta `OutputParserException`.
- **Cenário de regressão:** os dois estilos produzem saída estruturalmente equivalente para a mesma entrada.
- Todos os testes rodam em modo simulado, sem dependência de rede.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_cadeia_mvp.py -v
.\.venv\Scripts\python.exe -m pytest -v
```

## 7. Gates e fora de escopo

- **Gate:** `T01` e `T02` concluídas.
- **Fora de escopo:** recuperação automática de erros de parser e prompt PTCF completo (`T04`), ferramentas e agente ReAct (`T05`–`T07`).
- **Preservar:** contratos de domínio de `T01` e adaptadores de `T02`.

## 8. Critérios de Aceitação (DoD)

- [x] `PromptTemplate`, `ChatPromptTemplate`, `PydanticOutputParser`, `@chain` e LCEL implementados
- [x] `invoke`, `batch` e `stream` validados em testes automatizados
- [x] Notebook `01_cadeia_executavel_mvp.ipynb` completo e executável cobrindo os 6 critérios da Competência 1
- [x] As duas composições recebem o modelo explicitamente e passam nos testes isolados com o modelo simulado.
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
