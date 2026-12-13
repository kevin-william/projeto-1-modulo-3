# T02 - Adaptadores OpenCode Go, modelo simulado e vetorizador compatível

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T01`
> **Commit único:** `feat(adaptadores): implementar adaptador opencode go, modo simulado e vetorizador`

## 1. Por que

Todo o restante do sistema (chains, roteadores, agentes ReAct, memória e avaliadores) depende de uma camada de abstração de modelos compatível com `BaseChatModel` (LangChain) conectada diretamente ao OpenCode Go, além de um modo simulado determinístico para reprodução offline pelo avaliador e um vetorizador compatível com o índice FAISS já existente (`feature-hashing-bulas-1024d-v1`).

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **1. Visão Geral do Sistema e Decisões Arquiteturais**:

<!-- PLAN_EXCERPT_START -->
````text
| **LLM Principal** | **Adaptador direto para OpenCode Go** (`AdaptadorChatOpenCodeGo`, herdando `BaseChatModel` do `langchain_core`), via `httpx`, suportando protocolo Anthropic Messages (`/messages`) e compatibilidade OpenAI (`/chat/completions`), `bind_tools`, `invoke`, `batch` e `stream` (fallback controlado), com **modo simulado (dummy) explícito** para avaliação sem credenciais. | Enunciado (alternativa dummy) + `projeto-1-modulo-3-pos`. |
````
<!-- PLAN_EXCERPT_END -->

Trecho literal da seção **3. Estrutura de Diretórios Proposta**:

<!-- PLAN_EXCERPT_START -->
````text
│   ├── adaptadores/
│   │   ├── adaptador_opencode_go.py           # BaseChatModel direto para OpenCode Go (Anthropic / OpenAI-compatible)
│   │   ├── adaptador_modelo_simulado.py       # Modelo dummy deterministico para reproducao offline
│   │   ├── fabrica_de_modelos.py              # Factory para instanciar modelo real ou simulado
│   │   └── vetorizador_compativel.py          # Embeddings compativeis com feature-hashing-bulas-1024d-v1
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `fonte/configuracao/protocolos_de_dominio.py` | Criar (interfaces neutras) |
| Configuração | `pytest.ini` | Atualizar (filtro offline e marcadores) |
| Teste | `testes/dubles/` | Criar com os primeiros dublês tipados |
| Produção | `fonte/adaptadores/__init__.py` | Criar |
| Produção | `fonte/adaptadores/adaptador_opencode_go.py` | Criar |
| Produção | `fonte/adaptadores/adaptador_modelo_simulado.py` | Criar |
| Produção | `fonte/adaptadores/fabrica_de_modelos.py` | Criar |
| Produção | `fonte/adaptadores/vetorizador_compativel.py` | Criar |
| Teste | `testes/test_configuracao_e_banco.py` | Classificar os testes existentes para seleção por categoria |
| Teste | `testes/test_adaptadores.py` | Criar |

## 4. Como implementar

1. Implementar `AdaptadorChatOpenCodeGo(BaseChatModel)` via `httpx`, com URL base, modelo e protocolo configuráveis. Usar a API Anthropic Messages como configuração de referência do `minimax-m3`. Tratar a compatibilidade OpenAI como seleção explícita do adaptador. Cobrir `bind_tools` e a ida e volta da chamada de ferramenta, preservando o identificador da chamada e a mensagem de resultado em ambos os protocolos. Documentar se `stream` entrega um resultado agregado ou incremental. Remover credenciais de logs e exceções.
2. Implementar `AdaptadorModeloSimulado(BaseChatModel)` em `fonte/adaptadores/adaptador_modelo_simulado.py` com suporte a `bind_tools`, `invoke`, `batch` e `stream`, respondendo de forma determinística tanto para saídas JSON estruturadas quanto para ciclos de chamada de ferramentas do domínio de bulas.
3. Implementar `FabricaDeModelos` (padrão `Factory`) em `fonte/adaptadores/fabrica_de_modelos.py` selecionando explicitamente `opencode_go` ou `simulado` conforme `ConfiguracaoDoSistema` — sem troca silenciosa para simulado quando o modo real falhar por falta de chave.
4. Implementar `VetorizadorCompativelComBulas(Embeddings)` em `fonte/adaptadores/vetorizador_compativel.py` gerando vetores normalizados L2 de 1024 dimensões compatíveis com `feature-hashing-bulas-1024d-v1` (verificando exatamente o algoritmo usado em `projeto-1-modulo-3-pos` para compatibilidade total com `piloto_jev.faiss`).

5. Definir os nove protocolos listados no plano em `fonte/configuracao/protocolos_de_dominio.py`, usando tipos de domínio. Consumidores recebem as dependências por parâmetro. A fábrica recebe a configuração já carregada, e o adaptador HTTP recebe o cliente ou transporte explicitamente.
6. Registrar `unitario`, `integracao_local`, `integracao_real`, `opencode_go`, `openfda`, `faiss_integral`, `nli_real` e `langsmith` no `pytest.ini`. Preservar as opções existentes e somar `-m "not integracao_real"` a `addopts`. Classificar os testes existentes da T01 e os novos da T02 nas categorias correspondentes.
7. Introduzir os primeiros dublês tipados em memória em `testes/dubles/`. Usar `httpx.MockTransport` para testar a serialização e o round-trip sem rede. Marcar o teste autenticado da API OpenCode Go com `integracao_real` e `opencode_go`.

## 5. Testes no mesmo commit

- **Cenário positivo:** `AdaptadorModeloSimulado` executa `invoke`, `batch`, `stream` e `bind_tools`; `AdaptadorChatOpenCodeGo` serializa corretamente payload Anthropic e OpenAI (testado com `httpx.MockTransport`, sem rede); `VetorizadorCompativelComBulas` gera vetores 1024d normalizados L2.
- **Cenário negativo/fronteira:** `FabricaDeModelos` lança erro claro quando modo `opencode_go` é solicitado sem `OPENCODE_GO_API_KEY`; `AdaptadorChatOpenCodeGo` trata HTTP 401/500 sem vazar a chave de API.
- **Cenário de regressão:** usar entradas de referência do vetorizador de origem para conferir posições, valores e normalização do vetor. Cobrir texto vazio e confirmar a equivalência numérica dentro de tolerância declarada.
- Chamadas HTTP do adaptador real são testadas via `httpx.MockTransport` nos testes unitários.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_adaptadores.py -v
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pytest -m opencode_go
```

## 7. Gates e fora de escopo

- **Gate externo para o modo real:** chave OpenCode Go vinculada a uma assinatura ativa e acesso à rede. Confirmar que o modelo configurado completa uma chamada de ferramenta com resposta final antes da demonstração. Os testes locais usam transporte simulado.
- **Fora de escopo:** construção das chains (`T03`) e carregamento do índice FAISS (`T06`).
- **Preservar:** contratos definidos em `T01`.

## 8. Critérios de Aceitação (DoD)

- [x] Adaptador OpenCode Go, modo simulado, fábrica e vetorizador implementados
- [x] Testes automatizados escritos e passando (incluindo `httpx.MockTransport`)
- [x] Nenhuma credencial exposta em logs ou exceções
- [x] Os protocolos ficam no módulo neutro. Os testes provam a substituição de dependências por dublês e que `pytest` exclui o teste autenticado, enquanto `pytest -m opencode_go` o seleciona.
- [x] Consistência documental verificada com `python docs/validar_plano.py` na cópia de trabalho do planejamento
- [x] Checklist de qualidade `guia-padrao-projeto` concluído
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
