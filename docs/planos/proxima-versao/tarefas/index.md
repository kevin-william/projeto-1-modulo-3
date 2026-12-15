# Índice de tarefas — próxima versão

Plano de origem: [plano_proxima_versao.md](../plano_proxima_versao.md).

Cada tarefa corresponde a um commit independente, com testes e documentação das mudanças de comportamento no mesmo commit. T07 é uma decisão documental prévia; T12 é uma suíte adicional de regressão, sem alterar produção.

Progresso agregado: **12/12 tarefas concluídas (100%)**.

**Revisão posterior:** o reaproveitamento do Nível 3 foi suspenso por riscos de escopo, privacidade e validade das fontes. A conclusão anterior de T10–T12 não comprova que esse comportamento esteja disponível ou homologado na versão atual.

| Tarefa | Objetivo | Dependências | Commit | Status |
|---|---|---|---|---|
| [T01](T01-preparar-ambiente-reproduzivel.md) | Dependências reproduzíveis e preparação do ambiente | - | `build: preparar ambiente reproduzivel` | Concluída |
| [T02](T02-preparar-recursos-locais-da-aplicacao.md) | Preparação e validação dos recursos locais | T01 | `build: preparar recursos locais da aplicacao` | Concluída |
| [T03](T03-emitir-eventos-de-progresso-do-turno.md) | Eventos reais de progresso no orquestrador | T01 | `feat: emitir eventos de progresso do turno` | Concluída |
| [T04](T04-apresentar-progresso-da-consulta.md) | Progresso visível na interface | T03 | `feat: apresentar progresso da consulta` | Concluída |
| [T05](T05-listar-sessoes-persistidas-por-perfil-e-modo.md) | Listagem persistente de sessões | T01 | `feat: listar sessoes persistidas por perfil e modo` | Concluída |
| [T06](T06-permitir-retomar-sessoes-na-interface.md) | Seleção e retomada de sessões | T05 | `feat: permitir retomar sessoes na interface` | Concluída |
| [T07](T07-definir-politica-dos-tres-niveis-de-cache.md) | Desenho validado do cache e suas chaves | T01 | `docs: definir politica dos tres niveis de cache` | Concluída |
| [T08](T08-reutilizar-decisoes-intermediarias-validas.md) | Cache de decisões intermediárias | T07 | `feat: reutilizar decisoes intermediarias validas` | Concluída |
| [T09](T09-validar-e-reutilizar-preparo-documental.md) | Cache de preparo e índice documental | T02, T07 | `feat: validar e reutilizar preparo documental` | Concluída |
| [T10](T10-reutilizar-analises-documentais-verificadas.md) | Cache de análises verificadas | T07 | `feat: reutilizar analises documentais verificadas` | Concluída |
| [T11](T11-integrar-roteamento-dos-niveis-de-cache.md) | Roteamento e observabilidade dos caches | T08, T09, T10, T03 | `feat: integrar roteamento dos niveis de cache` | Concluída |
| [T12](T12-validar-fluxo-integrado-da-proxima-versao.md) | Homologação de regressão integrada | T04, T06, T11 | `test: validar fluxo integrado da proxima versao` | Concluída |

## Dependências e gates

T01 precede T02, T03, T05 e T07. T03 → T04; T05 → T06; T07 → T08/T09/T10; T02 → T09; T03 e T08–T10 → T11; T04, T06 e T11 → T12.

Publicar as branches quando o repositório remoto estiver definido. A origem do índice integral, a operação do nível 1, a análise compartilhável e a política de validade para fontes externas são decisões pendentes; não presumir suas respostas.

Validação literal: executar `python "C:/Users/lord_/OneDrive/Área de Trabalho/ia-skills/decompose-plan-atomic-tasks/scripts/verify_plan_excerpts.py" docs/planos/proxima-versao/tarefas --plan docs/planos/proxima-versao/plano_proxima_versao.md`.
