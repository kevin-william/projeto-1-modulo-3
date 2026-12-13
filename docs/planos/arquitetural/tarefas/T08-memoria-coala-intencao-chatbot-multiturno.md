# T08 - Memória CoALA, reconhecimento de intenção e chatbot multi-turno

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** - | **Previsão de término:** - | **Término real:** -
> **Responsável:** A definir
> **Dependências:** `T01`, `T02`, `T07`
> **Commit único:** `feat(memoria): implementar memoria coala, reconhecimento de intencao e chatbot multi-turno`

## 1. Por que

Esta tarefa implementa integralmente a **Competência 3 (6 critérios da rubrica)**: transforma o agente em um chatbot conversacional completo com memória de curto prazo (poda com `trim_messages` + sumarização incremental + persistência em SQLite) e memória de longo prazo fundamentada na **taxonomia CoALA** (semântica, episódica e procedural) com recuperação vetorial isolada por usuário, reconhecimento de intenção, extração de entidades e validação real em diálogos multi-turno com decomposição de consultas complexas.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **1. Visão Geral do Sistema e Decisões Arquiteturais**:

<!-- PLAN_EXCERPT_START -->
````text
| **Memória (Taxonomia CoALA)** | A sessão ativa usa checkpoint e poda. O SQLite guarda o histórico durável por perfil e sessão. A memória semântica guarda fatos declarados pelo perfil e a episódica recebe episódios aprovados. As regras procedurais ficam nas políticas e no prompt. | Competência 3 + Aulas 04 e 05. |
````
<!-- PLAN_EXCERPT_END -->

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
### Fase 3 — Competência 3: Memória de Curto e Longo Prazo (Chatbot) — *6 critérios*
- Documentar a estratégia de memória baseada na **taxonomia CoALA** (semântica, episódica e procedural) para o domínio de bulas/pacientes.
- Documentar comparativo arquitetural de ferramentas especializadas de memória (**LangMem**, **Mem0** e **Letta/MemGPT**) e justificar a arquitetura adotada.
- Implementar gerenciamento de janela combinando *sliding window* (`trim_messages`) / sumarização com busca vetorial de longo prazo.
- Implementar chatbot conversacional com persistência de sessão (equivalência explícita com `ConversationBufferMemory`), reconhecimento de intenção e extração de entidades (medicamentos, sintomas, alergias, perfil do paciente).
- Validar com conversa real multi-turno demonstrando manutenção de contexto e decomposição de consulta complexa no notebook `03_memoria_curto_longo_prazo_chatbot.ipynb`.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `fonte/memoria/gerenciador_de_janela.py` | Modificar (adicionar sumarização incremental à poda da T07) |
| Produção | `fonte/memoria/memoria_de_longo_prazo.py` | Criar |
| Produção | `fonte/memoria/reconhecedor_de_intencao.py` | Criar |
| Produção | `fonte/memoria/repositorio_de_sessoes.py` | Criar |
| Produção | `fonte/agente/orquestrador_de_conversa.py` | Criar |
| Documentação/Notebook | `cadernos/03_memoria_curto_longo_prazo_chatbot.ipynb` | Criar |
| Teste | `testes/test_memoria_e_chatbot.py` | Criar |

## 4. Como implementar

1. Estender a poda da T07 com sumarização incremental de turnos antigos. Manter as regras procedurais no prompt e nas políticas do agente. Registrar a origem dos fatos declarados pelo usuário e preservar correções posteriores.
2. Persistir fatos semânticos por perfil e recuperar apenas no espaço vetorial desse perfil. Preparar leitura e escrita de episódios com referência à verificação, cuja promoção será feita na T09.
3. Implementar `fonte/memoria/reconhecedor_de_intencao.py` retornando `EntidadesExtraidasDaConsulta` (intenção principal, medicamentos mencionados, sintomas, alergias e subperguntas decompostas).
4. Persistir histórico no SQLite por perfil e sessão, com identificador de turno único para evitar gravação duplicada em reexecuções. Usar o SQLite como fonte do histórico durável e o checkpoint como estado da sessão ativa. Reidratar o checkpoint a partir dos turnos confirmados após reinício ou falha, sem duplicar mensagens.
5. Encadear intenção, recuperação, janela de contexto, agente e persistência. Derivar a chave de checkpoint da combinação de perfil e sessão e concluir gravações do turno de forma consistente.
6. Criar `cadernos/03_memoria_curto_longo_prazo_chatbot.ipynb` com:
   - taxonomia CoALA aplicada ao domínio;
   - tabela comparativa entre **LangMem**, **Mem0** e **Letta/MemGPT** por arquitetura e caso de uso + justificativa da escolha;
   - demonstração de reconhecimento de intenção/extração de entidades e conversa real multi-turno com manutenção de contexto e decomposição de consulta complexa.

Receber `RepositorioDeSessoes`, `RepositorioDeMemoriaDeLongoPrazo`, `GerenciadorDeJanelaDeContexto` e o agente em `orquestrador_de_conversa.py` por parâmetro. Testar o fluxo com dublês em memória. Testar persistência e retomada separadamente com SQLite temporário.

## 5. Testes no mesmo commit

- **Cenário positivo:** conversa de 4+ turnos mantém medicamentos e alergias informados no turno 1; `GerenciadorDeJanela` poda histórico acima do limite e preserva resumo; `MemoriaDeLongoPrazo` recupera fato semântico de sessão anterior do mesmo usuário; `ReconhecedorDeIntencao` extrai medicamentos e intenção corretamente.
- **Cenário negativo/fronteira:** dois perfis usando o mesmo identificador de sessão permanecem isolados antes da recuperação vetorial, da leitura de histórico e do checkpoint. Falha e nova tentativa não gravam turno incompleto nem duplicado. Retomada após reinício recupera o histórico confirmado.
- **Cenário de regressão:** testes de `T01` a `T07` continuam passando.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_memoria_e_chatbot.py -v
.\.venv\Scripts\python.exe -m pytest -v
```

## 7. Gates e fora de escopo

- **Gate:** `T01`, `T02` e `T07` concluídas.
- **Fora de escopo:** verificação factual NLI e coerência lógica (`T09`), Streamlit (`T10`) e LangSmith (`T11`).
- **Preservar:** tabelas SQLite definidas em `T01` e construtor do agente de `T07`.

## 8. Critérios de Aceitação (DoD)

- [x] Gerenciador de janela, memória CoALA de longo prazo, reconhecedor de intenção, repositório de sessões e orquestrador implementados
- [x] Testes confirmam isolamento por perfil e sessão, retomada após reinício e consistência após uma falha seguida de nova tentativa.
- [x] Notebook `03_memoria_curto_longo_prazo_chatbot.ipynb` cobrindo os 6 critérios da Competência 3
- [x] O teste isolado do orquestrador cobre o fluxo sem abrir um banco ou índice real. A integração local cobre a persistência em SQLite.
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

A memória semântica mantém apenas o fato vigente por perfil, tipo e assunto. Perguntas não geram fatos. O caderno 03 demonstra quatro turnos em modo simulado e a retomada após recriar o agente e os repositórios.
