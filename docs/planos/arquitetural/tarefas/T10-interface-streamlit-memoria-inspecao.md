# T10 - Interface Streamlit conectada ao agente integrador e à memória

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T09`
> **Commit único:** `feat(interface): construir aplicacao streamlit com memoria e inspecao de ferramentas`

## 1. Por que

A Competência 5 exige a integração do agente completo a uma interface **Streamlit** que reutilize o executor e a memória já construídos, permitindo interação real multi-turno (inclusive para a gravação do vídeo de demonstração), inspeção transparente das ferramentas acionadas e exibição do selo de verificação factual/lógica.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **1. Visão Geral do Sistema e Decisões Arquiteturais**:

<!-- PLAN_EXCERPT_START -->
````text
| **Interface** | **Streamlit** (`aplicacao_streamlit.py`) com chat multi-turno, gerenciamento de `session_state`, inspeção de chamadas de ferramentas, fontes e justificativas curtas, painel de memória ativa e selo de verificação factual/lógica. | Competência 5 + Aula 08. |
````
<!-- PLAN_EXCERPT_END -->

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
- Construir a interface **Streamlit** (`aplicacao_streamlit.py`) integrada ao orquestrador e à memória.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `aplicacao_streamlit.py` | Criar |
| Teste | `testes/test_interface_streamlit.py` | Criar |
| Documentação | `README.md` | Modificar (adicionar instruções de execução do Streamlit) |

## 4. Como implementar

1. Criar `aplicacao_streamlit.py` conectada exclusivamente ao `OrquestradorDeConversa` (sem duplicar lógica de negócio na camada de interface).
2. Manter em `st.session_state` a seleção do perfil sintético, sessão e modo. Isolar histórico persistido e inspeção por perfil, sessão e modo. A memória de fatos declarados continua por perfil. Nova conversa recebe novo identificador de sessão.
3. Na barra lateral, exibir controles de perfil/sessão, botão de nova conversa, lista de ferramentas ativas e resumo das memórias de longo prazo recuperadas para o usuário atual.
4. Na área principal de chat, renderizar cada resposta do agente acompanhada de:
   - painel com chamadas de ferramentas, argumentos e retornos sanitizados, referências e justificativas curtas baseadas em eventos observáveis,
   - estado de verificação e origem das evidências (incluindo amostra quando usada), conforme o resultado do orquestrador.
5. Atualizar `README.md` com o comando `streamlit run aplicacao_streamlit.py`.

Usar o orquestrador montado explicitamente na entrada da aplicação. Injetar a montagem simulada no teste da interface, mantendo a execução local independente de integrações externas.

## 5. Testes no mesmo commit

- **Cenário positivo:** teste automatizado usando `streamlit.testing.v1.AppTest` carrega `aplicacao_streamlit.py` em modo simulado, envia uma consulta multi-turno e verifica renderização da resposta, da trajetória de ferramentas e do selo de verificação.
- **Cenário negativo/fronteira:** alternar perfil com o mesmo identificador de sessão, trocar de modo e iniciar nova conversa. Verificar a memória exibida, a ausência de eventos do contexto anterior e a renderização da mensagem de limitação da T09.
- **Cenário de regressão:** testes do núcleo (`T01` a `T09`) permanecem sem alterações e passando.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_interface_streamlit.py -v
.\.venv\Scripts\python.exe -m pytest -v
```

## 7. Gates e fora de escopo

- **Gate:** `T09` concluída e `streamlit` instalado no `.venv`.
- **Fora de escopo:** avaliação no LangSmith (`T11`) e geração do relatório PDF (`T12`).
- **Preservar:** `OrquestradorDeConversa` de `T09` sem acoplamento a `streamlit`.

## 8. Critérios de Aceitação (DoD)

- [x] `aplicacao_streamlit.py` implementada e integrada ao `OrquestradorDeConversa`
- [x] Testes automatizados com `AppTest` escritos e passando
- [x] `README.md` atualizado com instruções de execução da interface
- [x] O teste de interface roda na suíte offline com orquestração configurada explicitamente.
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
| Validação do usuário | Concluída |

**Progresso geral:** 100%
