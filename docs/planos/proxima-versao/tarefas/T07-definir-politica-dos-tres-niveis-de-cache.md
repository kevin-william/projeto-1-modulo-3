# T07 - Desenho validado do cache e suas chaves

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-13 | **Fim previsto:** 2026-12-13 | **Fim real:** 2026-12-13
> **Responsável:** A definir
> **Dependências:** T01
> **Commit único:** `docs: definir politica dos tres niveis de cache`

## 1. Por que

Entregar desenho validado do cache e suas chaves de forma revisável e reversível, incluindo a validação e a documentação diretamente afetada.

## 2. Referência exata no plano

Plano: [plano_proxima_versao.md](../plano_proxima_versao.md)

<!-- PLAN_EXCERPT_START -->
````text
No projeto de referência, o nível 1 armazena **decisões Jev**, o nível 2 armazena **preparo e índice**, e o nível 3 armazena **análises e pares verificados**. Adaptar a arquitetura, os contratos e as regras de validade ao fluxo deste projeto; não copiar cegamente as chaves ou afirmar equivalência com uma etapa Jev inexistente.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

- Produção ou documento de decisão: docs/planos/proxima-versao/ e arquivos de configuração propostos.
- Testes: arquivos pertinentes em `testes/`, definidos junto da implementação.
- Documentação: `README.md` e configuração de exemplo quando o comportamento de uso mudar.

## 4. Como implementar

1. Mapear operações existentes, contratos, chaves, versões, expiração, privacidade e roteamento; registrar decisões e alternativas.
2. Preservar contratos e dados anteriores, sem alterar comportamentos fora desta tarefa.
3. Resolver os gates abaixo antes de assumir decisões ainda abertas no plano.

## 5. Testes no mesmo commit

- Validar matriz de cenários e rastreabilidade com o plano; não alterar comportamento de produção.
- Acrescentar regressão para comportamento anterior e usar substitutos controlados para dependências externas quando apropriado.
- A tarefa documental e a suíte de regressão final são exceções explicitadas no índice.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not openfda" -q
python docs/validar_plano.py
```

Executar também os testes direcionados aos arquivos alterados e a validação de trechos literais descrita no índice. Registrar dependências externas que impeçam execução.

## 7. Gates e fora de escopo

- Exceção de tarefa apenas documental: o plano exige decisão anterior à implementação; depende da escolha do equivalente ao Jev e da validade de fontes externas.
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
| Implementação | Concluída (especificação documental em `docs/planos/proxima-versao/politica_cache_tres_niveis.md`) |
| Testes | Exceção documental registrada (sem alteração de comportamento de produção) |
| Documentação | Concluída |
| Validação do usuário | Aprovada |

**Progresso geral:** 100%
