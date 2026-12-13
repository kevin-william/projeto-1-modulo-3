# T06 - Text-to-Query SQLite seguro, FAISS existente e transformação de consulta

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T01`, `T02`, `T05`
> **Commit único:** `feat(ferramentas): implementar text-to-sql seguro, busca faiss e reescrita de consulta`

## 1. Por que

Esta tarefa implementa o núcleo da **Competência 4 (5 critérios da rubrica)**: consultas estruturadas via **Text-to-Query seguro** (SQLite somente leitura), agente/ferramenta de recuperação conectada diretamente ao **índice FAISS já existente** (`piloto_jev.faiss`, sem reconstruir o pipeline de indexação, com índice portátil de amostra para reprodução externa) e **transformação de consulta** (reescrita clínica + Multi-Query) para corrigir falhas reais de recuperação por descompasso de vocabulário, com evidência completa no notebook `04`.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **1. Visão Geral do Sistema e Decisões Arquiteturais**:

<!-- PLAN_EXCERPT_START -->
````text
| **Base Vetorial (FAISS Existente)** | Reusar `piloto_jev.faiss` e metadados do projeto anterior (4.174 trechos, `feature-hashing-bulas-1024d-v1`, `IndexFlatIP`). A amostra portátil é selecionada explicitamente e identificada nos resultados. O diagnóstico acadêmico usa o acervo integral. | Competência 4 + Aulas 04 e 06. |
````
<!-- PLAN_EXCERPT_END -->

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
  - **Text-to-Query:** gerador e executor de SQL seguro somente leitura sobre o banco SQLite de medicamentos/interações.
- Conectar o agente de recuperação ao **índice FAISS existente** (`piloto_jev.faiss`, 4.174 chunks) sem reconstruir a indexação.
- Executar bateria de casos difíceis, **diagnosticar pelo menos uma falha real de recuperação** inspecionando os documentos-fonte retornados (ex.: descompasso de vocabulário leigo vs técnico — *"remédio para afinar o sangue"* vs *"anticoagulante / varfarina"*) e aplicar + justificar **transformação de consulta** (reescrita clínica + Multi-Query) provando a melhora nos documentos recuperados no notebook `04_ferramentas_externas_sql_rag_diagnostico.ipynb`.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Produção | `fonte/ferramentas/ferramenta_consulta_sql.py` | Criar |
| Produção | `fonte/ferramentas/ferramenta_busca_vetorial.py` | Criar |
| Produção | `fonte/ferramentas/transformador_de_consulta.py` | Criar |
| Dados | `dados/amostra_bulas/` | Criar (pequena amostra portátil de trechos de bulas) |
| Dados | `dados/indice_vetorial_amostra/` | Criar (índice FAISS portátil de fallback compatível) |
| Documentação/Notebook | `cadernos/04_ferramentas_externas_sql_rag_diagnostico.ipynb` | Criar |
| Teste | `testes/test_sql_e_busca_vetorial.py` | Criar |

## 4. Como implementar

1. Implementar `fonte/ferramentas/ferramenta_consulta_sql.py` com:
   - a conexão do Text-to-Query é somente leitura e autoriza apenas consultas às tabelas `medicamentos` e `interacoes_registradas`, com autorização aplicada pelo SQLite. Limitar o tempo de execução e a quantidade de linhas. Usar parâmetros para os valores informados pelo usuário e apresentar ao modelo apenas o esquema autorizado.
   - tradutor Text-to-Query (modelo de linguagem + fallback determinístico seguro em modo simulado) e ferramenta `@tool` `consultar_dados_estruturados_de_medicamentos`.
2. Carregar o par `piloto_jev.faiss` e `piloto_jev_chunks.json` por caminho configurável. Conferir dimensão, tipo de índice, quantidade de vetores e correspondência dos metadados. Ao selecionar o modo amostra, informar a origem em cada resultado. Se o acervo integral for solicitado e estiver ausente ou inválido, retornar erro claro.
3. Aplicar reescrita clínica e Multi-Query com deduplicação. Preservar a consulta original, as entidades e os qualificadores. Termos sugeridos pela reescrita ficam identificados como hipóteses de busca.
4. Criar o notebook `cadernos/04_ferramentas_externas_sql_rag_diagnostico.ipynb` documentando:
   - catálogo de ferramentas por tipo (hardcoded, semântica, API externa/interna, Text-to-Query);
   - recuperação sobre o índice FAISS existente;
   - executar buscas antes e depois da reescrita sobre o mesmo índice e com o mesmo `k`. Registrar consulta, trechos retornados, referências esperadas, métrica de relevância (por exemplo, acerto entre os primeiros `k` resultados) e um caso de controle.

Adaptar consulta estruturada e recuperação aos protocolos `ConsultorSqlSeguro` e `BuscadorVetorialDeBulas`. A suíte padrão usa SQLite temporário e a amostra portátil nos testes de integração local. Marcar a consulta ao acervo integral com `integracao_real` e `faiss_integral`.

## 5. Testes no mesmo commit

- **Cenário positivo:** consultas `SELECT` válidas retornam registros esperados do SQLite; busca FAISS retorna trechos relevantes com metadados; transformação de consulta converte linguagem leiga (*"remédio para afinar o sangue"*) em consultas técnicas e eleva a relevância dos trechos recuperados.
- **Cenário negativo/fronteira:** negar leitura de perfis e históricos, negar escrita e encerrar consultas que excedam o orçamento. Índice incompatível ou consulta sem evidência retorna estado explícito.
- **Cenário de regressão:** uma cópia limpa reproduz a amostra sem o repositório vizinho. Incluir um manifesto com origem e parâmetros da amostra e registrar o comando ou processo de geração. O diagnóstico acadêmico usa o acervo integral.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest testes/test_sql_e_busca_vetorial.py -v
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pytest -m faiss_integral
```

## 7. Gates e fora de escopo

- **Gate externo:** presença do índice `projeto-1-modulo-3-pos/data/validacao_v4/lote_integral_v43/754dbc7fbde6ad2c0407/indice/piloto_jev.faiss` para execução com os 4.174 trechos reais (a amostra cobre a reprodução portátil).
- **Fora de escopo:** reconstrução do pipeline Jev de indexação (explicitamente vedado pelo enunciado), memória de sessão (`T08`) e verificação NLI (`T09`).
- **Preservar:** `VetorizadorCompativelComBulas` de `T02` e schema SQLite de `T01`.

## 8. Critérios de Aceitação (DoD)

- [x] Text-to-SQL seguro, carregador FAISS existente + fallback portátil e transformador de consulta implementados
- [x] Notebook `04` comprova a recuperação no acervo integral e registra a comparação antes/depois com fontes e métrica. O modo amostra funciona em uma cópia limpa.
- [x] Testes confirmam leitura das tabelas permitidas, rejeição de leitura de dados de perfil e histórico, bloqueio de escrita e aplicação dos limites.
- [x] Busca vetorial e consulta estruturada são substituíveis por dublês nos consumidores. A seleção `faiss_integral` usa o acervo integral.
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
