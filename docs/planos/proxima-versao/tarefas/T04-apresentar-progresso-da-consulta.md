# T04 - Progresso visível na interface

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-13 | **Fim previsto:** 2026-12-13 | **Fim real:** 2026-12-13
> **Responsável:** A definir
> **Dependências:** T03
> **Commit único:** `feat: apresentar progresso da consulta`

## 1. Por que

Entregar progresso visível na interface de forma revisável e reversível, incluindo a validação e a documentação diretamente afetada.

## 2. Referência exata no plano

Plano: [plano_proxima_versao.md](../plano_proxima_versao.md)

<!-- PLAN_EXCERPT_START -->
````text
4. Exibir indicador acessível com etapa atual e mensagens simples, sem porcentagem inventada. Em falhas, encerrar o indicador e informar a ação possível, sem mostrar credenciais, payloads ou dados pessoais desnecessários.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

- Produção ou documento de decisão: aplicacao_streamlit.py e testes/test_interface_streamlit.py.
- Testes: arquivos pertinentes em `testes/`, definidos junto da implementação.
- Documentação: `README.md` e configuração de exemplo quando o comportamento de uso mudar.

## 4. Como implementar

1. Consumir eventos ao vivo no contexto seguro do Streamlit e apresentar progresso e término ou falha sem porcentagens fictícias.
2. Preservar contratos e dados anteriores, sem alterar comportamentos fora desta tarefa.
3. Resolver os gates abaixo antes de assumir decisões ainda abertas no plano.

## 5. Testes no mesmo commit

- Testar execução lenta, erro, conclusão e isolamento entre turnos e perfis.
- Acrescentar regressão para comportamento anterior e usar substitutos controlados para dependências externas quando apropriado.
- A tarefa documental e a suíte de regressão final são exceções explicitadas no índice.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not openfda" -q
python docs/validar_plano.py
```

Executar também os testes direcionados aos arquivos alterados e a validação de trechos literais descrita no índice. Registrar dependências externas que impeçam execução.

## 7. Gates e fora de escopo

- Não executar chamadas Streamlit em threads sem contexto; validar a estratégia de atualização.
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
