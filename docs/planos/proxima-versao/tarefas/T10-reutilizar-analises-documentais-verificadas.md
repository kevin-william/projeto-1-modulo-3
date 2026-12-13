# T10 - Cache de análises verificadas

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-13 | **Fim previsto:** 2026-12-13 | **Fim real:** 2026-12-13
> **Responsável:** A definir
> **Dependências:** T07
> **Commit único:** `feat: reutilizar analises documentais verificadas`

## 1. Por que

Entregar cache de análises verificadas de forma revisável e reversível, incluindo a validação e a documentação diretamente afetada.

## 2. Referência exata no plano

Plano: [plano_proxima_versao.md](../plano_proxima_versao.md)

<!-- PLAN_EXCERPT_START -->
````text
3. **Nível 3 — análises verificadas:** modelar resultados documentais estruturados reutilizáveis para medicamentos ou pares, quando houver identidade, escopo, evidências e validação suficientes. Usar chave canônica para pares apenas quando a operação for simétrica, preservando a direção de cada evidência. Respostas livres que dependam de histórico ou de dados do perfil não são compartilháveis por padrão.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

- Produção ou documento de decisão: fonte/agente/orquestrador_de_conversa.py e novo repositório de análises.
- Testes: arquivos pertinentes em `testes/`, definidos junto da implementação.
- Documentação: `README.md` e configuração de exemplo quando o comportamento de uso mudar.

## 4. Como implementar

1. Persistir e recuperar apenas análises estruturadas completas e verificadas, com proveniência e invalidação.
2. Preservar contratos e dados anteriores, sem alterar comportamentos fora desta tarefa.
3. Resolver os gates abaixo antes de assumir decisões ainda abertas no plano.

## 5. Testes no mesmo commit

- Testar hit, miss, inversão de pares quando aplicável, expiração, erro e isolamento de perfil.
- Acrescentar regressão para comportamento anterior e usar substitutos controlados para dependências externas quando apropriado.
- A tarefa documental e a suíte de regressão final são exceções explicitadas no índice.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not openfda" -q
python docs/validar_plano.py
```

Executar também os testes direcionados aos arquivos alterados e a validação de trechos literais descrita no índice. Registrar dependências externas que impeçam execução.

## 7. Gates e fora de escopo

- Bloqueada até definição de análise compartilhável e validade das fontes; não compartilhar respostas personalizadas.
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
