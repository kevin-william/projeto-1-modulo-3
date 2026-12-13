# T03 - Eventos reais de progresso no orquestrador

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-13 | **Fim previsto:** 2026-12-13 | **Fim real:** 2026-12-13
> **Responsável:** A definir
> **Dependências:** T01
> **Commit único:** `feat: emitir eventos de progresso do turno`

## 1. Por que

Entregar eventos reais de progresso no orquestrador de forma revisável e reversível, incluindo a validação e a documentação diretamente afetada.

## 2. Referência exata no plano

Plano: [plano_proxima_versao.md](../plano_proxima_versao.md)

<!-- PLAN_EXCERPT_START -->
````text
1. Definir eventos de progresso independentes da interface, com identidade do turno, etapa, estado e horário. A emissão deve ser opcional para não acoplar o orquestrador ao Streamlit.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

- Produção ou documento de decisão: fonte/agente/orquestrador_de_conversa.py, fonte/observabilidade/registrador_de_execucao.py.
- Testes: arquivos pertinentes em `testes/`, definidos junto da implementação.
- Documentação: `README.md` e configuração de exemplo quando o comportamento de uso mudar.

## 4. Como implementar

1. Definir contrato opcional e emitir eventos reais com escopo de turno para preparação, agente, fontes, verificação e persistência.
2. Preservar contratos e dados anteriores, sem alterar comportamentos fora desta tarefa.
3. Resolver os gates abaixo antes de assumir decisões ainda abertas no plano.

## 5. Testes no mesmo commit

- Verificar ordem de eventos, falhas, identidade do turno e execução sem observador.
- Acrescentar regressão para comportamento anterior e usar substitutos controlados para dependências externas quando apropriado.
- A tarefa documental e a suíte de regressão final são exceções explicitadas no índice.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not openfda" -q
python docs/validar_plano.py
```

Executar também os testes direcionados aos arquivos alterados e a validação de trechos literais descrita no índice. Registrar dependências externas que impeçam execução.

## 7. Gates e fora de escopo

- Não criar interface nem expor dados pessoais nos eventos.
- Respeitar as dependências declaradas e manter o escopo de um único commit.

## 8. Critérios de aceite

- [x] Comportamento ou decisão documental implementada conforme escopo.
- [x] Testes pertinentes executados no mesmo commit, ou exceção documental registrada.
- [x] Documentação afetada atualizada.
- [x] Trechos literais e referências validados.
- [x] Um commit com a mensagem planejada.

---
## Situação de implementação

| Item | Status |
|---|---|
| Implementação | Concluída |
| Testes | Concluídos |
| Documentação | Concluída |
| Validação do usuário | Pendente |

**Progresso geral:** 100%
