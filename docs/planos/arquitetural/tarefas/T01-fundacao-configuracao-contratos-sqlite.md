# T01 - Fundação de configuração, contratos de domínio e inicialização do SQLite

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** Nenhuma
> **Commit único:** `chore(fundacao): configurar ambiente, contratos e banco sqlite`

## 1. Por que

Antes de implementar adaptadores de LLM, chains ou ferramentas, o repositório precisa de configuração tipada de ambiente, contratos Pydantic compartilhados pelo domínio de bulas/interações e um banco SQLite inicializado de forma determinística. Agrupar configuração, contratos base e inicialização do banco em um único commit entrega uma fundação executável e testável imediatamente, sem código órfão.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **1. Visão Geral do Sistema e Decisões Arquiteturais**:

<!-- PLAN_EXCERPT_START -->
````text
| **Banco Estruturado (SQLite)** | Banco relacional SQLite com tabelas de `medicamentos`, `interacoes_registradas`, `perfis_de_pacientes`, `medicamentos_do_paciente` e `historico_de_conversas`, consultado via **Text-to-Query seguro** (conexão somente leitura, acesso restrito às tabelas de referência e limites de execução). | Competência 4 + Aula 06. |
````
<!-- PLAN_EXCERPT_END -->

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
### Fase 0 — Fundação, Ambiente e Adaptador OpenCode Go
- Criar ambiente virtual Python 3.12 (`.venv`), `requirements.txt`, `.env.example`, `.gitignore` e `pytest.ini`.
- Implementar `AdaptadorChatOpenCodeGo` (`BaseChatModel` com `bind_tools`, `invoke`, `batch`, `stream`) + `AdaptadorModeloSimulado` (modo dummy explícito e reprodutível).
- Criar `scripts/inicializar_banco_de_dados.py` para popular o SQLite de medicamentos/interações e documentar os caminhos configuráveis do índice FAISS e da amostra portátil. O carregador é entregue na T06.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `.env.example` | Criar |
| Produção | `pytest.ini` | Criar |
| Produção | `fonte/__init__.py` | Criar |
| Produção | `fonte/configuracao/__init__.py` | Criar |
| Produção | `fonte/configuracao/configuracao_do_sistema.py` | Criar |
| Produção | `fonte/configuracao/contratos_de_dominio.py` | Criar |
| Produção | `scripts/inicializar_banco_de_dados.py` | Criar |
| Teste | `testes/test_configuracao_e_banco.py` | Criar |
| Documentação | `README.md` | Criar (visão geral, ambiente e execução inicial) |

## 4. Como implementar

1. Criar `.env.example` documentando as variáveis de ambiente (OpenCode Go, modo simulado explícito, caminhos do SQLite e índice FAISS existente/amostra, LangSmith e verificação factual), sem nenhum segredo real.
2. Criar `pytest.ini` apontando `testpaths = testes` e `pythonpath = .`.
3. Implementar `ConfiguracaoDoSistema` (Pydantic Settings) em `fonte/configuracao/configuracao_do_sistema.py` com funções atômicas para carregar e validar configurações do ambiente.
4. Implementar os contratos Pydantic de análise, entidades, interações, evidências e verificação. Cada evidência carrega identificador, referência, trecho ou dado retornado e origem (acervo integral, amostra, catálogo SQLite, API externa ou regra interna). Definir resultados distintos para dados encontrados, ausência de dados e indisponibilidade.
5. Criar as cinco tabelas do plano com chaves, integridade referencial e inicialização idempotente. Cada interação de referência deve registrar sua origem e o trecho ou registro que a sustenta. Os perfis e históricos usados em testes e na demonstração são sintéticos.
6. Criar o `README.md` com os comandos de criação do ambiente Python 3.12, instalação, inicialização e teste. Incluir `.gitignore` e `requirements.txt` existentes no primeiro commit. Registrar as versões efetivamente usadas na validação e documentar como reconstituir o ambiente.

## 5. Testes no mesmo commit

- **Cenário positivo:** `ConfiguracaoDoSistema` carrega valores padrão e variáveis customizadas de ambiente; `inicializar_banco_de_dados` cria todas as 5 tabelas e popula dados consultáveis via `sqlite3`.
- **Cenário negativo/fronteira:** contratos Pydantic rejeitam níveis de gravidade inválidos ou listas vazias obrigatórias; reexecutar `inicializar_banco_de_dados` não duplica registros (idempotência).
- **Cenário de regressão:** o banco é criado em diretório temporário (`tmp_path`) nos testes para não poluir `dados/`.
- Todos os testes desta tarefa são unitários/integração local com SQLite em `tmp_path`, sem chamadas de rede.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_configuracao_e_banco.py -v
.\.venv\Scripts\python.exe scripts/inicializar_banco_de_dados.py
```

## 7. Gates e fora de escopo

- **Gate:** ambiente `.venv` com Python 3.12 e dependências de `requirements.txt` instaladas antes da execução dos testes.
- **Fora de escopo:** adaptadores de LLM (`T02`), chains (`T03`), ferramentas de busca SQL/FAISS (`T06`).
- **Preservar:** `.gitignore` já existente (apenas `README.md` como `.md` rastreado) e `requirements.txt`.

## 8. Critérios de Aceitação (DoD)

- [x] Uma instalação Python 3.12 em ambiente limpo executa os comandos do README. Popular o banco duas vezes preserva a quantidade de registros e a proveniência.
- [x] Testes automatizados escritos e passando
- [x] `README.md` inicial criado com instruções de setup
- [x] Consistência documental verificada com `python docs/validar_plano.py` na cópia de trabalho do planejamento
- [x] Checklist de qualidade (sem siglas/abreviações de domínio, funções atômicas) concluído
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
