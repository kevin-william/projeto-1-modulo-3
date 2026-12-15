# Política e Desenho Validado do Cache em Três Níveis (T07)

**Origem:** [plano_proxima_versao.md](plano_proxima_versao.md) — Seção 4 (*Cache em três níveis*).  
**Estado:** Aprovado para implementação nas tarefas T08, T09, T10 e T11.

> **Nota arquitetural:** Este projeto não possui etapa equivalente ao cache **Jev** do projeto de referência (`projeto-1-modulo-3-pos`). Os três níveis abaixo foram adaptados diretamente às responsabilidades reais deste repositório, sem afirmar equivalência artificial com uma etapa inexistente.

---

## 1. Visão Geral dos Três Níveis

| Nível | Responsabilidade neste projeto | Artefato / Persistência | Escopo de isolamento | Validação / Expiração |
|---|---|---|---|---|
| **Nível 1** | Decisões intermediárias de inferência NLI (`classificar(premissa, hipótese)`) | Tabela SQLite `cache_decisoes_nli` | **Por perfil** + modo (`real`/`simulado`) | Hash exato de textos, modelo, revisão, pré-processamento + retenção configurável (padrão 168h / 7 dias) |
| **Nível 2** | Preparo documental e validação do índice FAISS existente | Manifesto JSON ao lado do índice (`<prefixo>_manifesto.json`) | Global ao artefato de índice (`amostra` ou `integral`) | Hashes SHA-256 dos arquivos, versão do formato, segmentador, vetorizador, dimensão e contagem (sem TTL) |
| **Nível 3** | Análises documentais estruturadas e verificadas de interações | Tabela SQLite `cache_analises_verificadas` | Compartilhável entre perfis **somente** quando 100% independente de dados pessoais e histórico; isolado por modo (`real`/`simulado`) | Todas as evidências válidas (openFDA TTL 24h), versões coincidentes e verificação factual + coerência aprovadas |

---

## 2. Especificação por Nível

### 2.1 Nível 1 — Decisões intermediárias NLI (T08)

- **Operação cacheada:** `EstrategiaDeInferencia.classificar(premissa, hipotese)` em `fonte/verificacao/verificador_factual.py`.
- **Chave canônica (SHA-256):**
  - `identificador_do_perfil` (isolamento por perfil para evitar vazamento entre usuários, já que hashes não anonimizam dados pessoais presentes na hipótese);
  - `modo_de_verificacao_factual` (`real` ou `simulado`);
  - `nome_do_modelo` e `revisao_do_modelo`;
  - `versao_preprocessamento` (ex.: `nli-preproc-v1`);
  - `sha256(premissa)` e `sha256(hipotese)` sobre os textos exatos.
- **Valor persistido:** `classificacao` (`sustentacao`, `contradicao` ou `neutralidade`) e `confianca` (`float` em `[0.0, 1.0]`), além de `criado_em`, `expira_em`, `ultimo_acesso_em` e `tamanho_bytes`.
- **Reaplicação de limiar:** `VerificadorFactualPorInferencia` continua aplicando `self.limiar` sobre `(classificacao, confianca)` a cada consulta; alterar `LIMIAR_DE_VERIFICACAO_FACTUAL` não exige repetir a inferência NLI.
- **Exclusões obrigatórias:**
  - Nunca armazenar exceções, timeouts, erros de carregamento local do modelo ou `ClassificacaoFactual.INDISPONIVEL`.
  - Nunca registrar `premissa` ou `hipotese` em logs ou eventos de observabilidade.
- **Retenção e privacidade:** prazo de retenção configurável (`CACHE_RETENCAO_NLI_HORAS`, padrão `168` horas).

### 2.2 Nível 2 — Preparo documental e índice FAISS (T09)

- **Estratégia:** validar e reaproveitar o índice FAISS já existente via manifesto verificável, **sem duplicar o índice FAISS** e **sem presumir download do índice integral**.
- **Campos do manifesto (`ManifestoDeIndiceFaiss`):**
  - `versao_do_formato` (ex.: `"1.0.0"`);
  - `modo_do_indice` (`"amostra"` ou `"integral"`);
  - `versao_do_segmentador` (ex.: `"chunks-v1"`);
  - `identificador_do_vetorizador` (`"feature-hashing-bulas-1024d-v1"`);
  - `dimensao` (`1024`);
  - `tipo_de_indice` (`"IndexFlatIP"`);
  - `quantidade_de_vetores` (`int`);
  - `arquivo_faiss`, `sha256_faiss`;
  - `arquivo_metadados`, `sha256_metadados`;
  - `gerado_em_utc`.
- **Regras de validade:**
  - Não usa TTL temporal: é válido enquanto o manifesto existir, os hashes SHA-256 dos arquivos conferirem e os parâmetros de formato/vetorizador/dimensão coincidirem.
  - Divergência de hash, arquivo ausente, dimensão/vetorizador incompatível ou manifesto corrompido invalida o cache e retorna diagnóstico orientando como preparar ou fornecer o índice.
  - Para `MODO_DO_INDICE_VETORIAL=integral`, mantém-se a regra de T02: validar apenas o caminho local informado em `CAMINHO_DO_INDICE_FAISS_INTEGRAL`.

### 2.3 Nível 3 — Análises documentais estruturadas verificadas (T10)

- **Restrição central:** **respostas livres do assistente nunca são compartilhadas no Nível 3**, pois podem depender do histórico da sessão ou de declarações pessoais do perfil.
- **Contrato estruturado (`AnaliseDocumentalVerificada`):**
  - `escopo`: `"interacao_par_simetrica"` ou `"consulta_direcional_bula"`;
  - `medicamento_origem`, `medicamento_destino`, `simetrica: bool`;
  - `chave_canonica`:
    - Se `simetrica=True`: par ordenado lexicograficamente (`par::<min>::<max>`), preservando em cada evidência qual medicamento é origem e qual é destino;
    - Se `simetrica=False`: par direcional ordenado (`dir::<origem>-><destino>`), para consultas como *"o que a bula de A diz sobre B?"*;
  - `modo_de_execucao` (`real` ou `simulado`), `versao_do_prompt`, `versao_das_regras`, `versao_do_verificador`, `modelo_utilizado`, `revisao_do_modelo`;
  - `nivel_de_gravidade`, `resumo_documental`, `recomendacao_informativa`;
  - `evidencias`: lista de evidências rastreáveis contendo `identificador`, `referencia`, `trecho_ou_dado`, `origem`, `medicamento_origem`, `medicamento_destino`, `obtido_em_utc`, `expira_em_utc` (opcional);
  - `independente_de_perfil: Literal[True]` (verificado explicitamente antes de persistir);
  - `verificacao_factual_aprovada: Literal[True]` e `coerencia_aprovada: Literal[True]`;
  - `obtido_em_utc` e `expira_em_utc` (menor expiração entre todas as evidências constituintes; `None` se todas forem estáticas/locais).
- **Pré-condição de reutilização:**
  - Uma análise só é persistida quando completa, verificada (`sustentacao` + `coerente=True`), sem fonte `INDISPONIVEL`, com evidências não vazias e comprovadamente independente de perfil/histórico.
  - Ao recuperar, todas as evidências e versões precisam estar válidas. Se uma fonte externa (como openFDA) expirou e estiver indisponível na revalidação, **nunca** servir o cache vencido como dado atual — seguir o fluxo normal de indisponibilidade.
  - Um hit de Nível 3 fornece fatos documentais verificados ao fluxo, sem contornar o contexto individual do perfil nem as validações pertinentes.

---

## 3. Política de Validade, Concorrência e Armazenamento

| Parâmetro | Variável de ambiente proposta | Valor inicial padrão | Observação |
|---|---|---|---|
| Habilitação geral | `CACHE_HABILITADO` | `true` | Permite desabilitar caches para diagnóstico/comparação |
| TTL evidências openFDA | `CACHE_TTL_OPENFDA_HORAS` | `24` | Proposta operacional contada a partir da obtenção |
| Retenção Nível 1 (NLI) | `CACHE_RETENCAO_NLI_HORAS` | `168` | 7 dias para limitar dados derivados de usuários |
| Limite SQLite de cache | `CACHE_LIMITE_MB` | `500` | Aplicado exclusivamente às tabelas de cache |

- **Migração SQLite aditiva:** tabelas `cache_decisoes_nli` e `cache_analises_verificadas` criadas com `CREATE TABLE IF NOT EXISTS` e índices dedicados (`expira_em`, `ultimo_acesso_em`), sem alterar tabelas existentes (`medicamentos`, `interacoes_registradas`, `perfis_de_pacientes`, `medicamentos_do_paciente`, `historico_de_conversas`, `memorias_coala`).
- **Transações e concorrência:** uso de `BEGIN IMMEDIATE`, `PRAGMA busy_timeout`, escrita atômica por `INSERT OR REPLACE` / `ON CONFLICT DO UPDATE` para evitar gravações parciais ou corridas entre turnos simultâneos.
- **Política de limpeza:** ao exceder `CACHE_LIMITE_MB` (medido pela soma de `tamanho_bytes` das tabelas de cache), remover primeiro entradas expiradas e em seguida as menos recentemente usadas (`ultimo_acesso_em ASC`). **Nunca** apagar sessões, memórias ou dados de origem.

---

## 4. Roteamento e Observabilidade (T11)

1. **Ordem de consulta:**
   - **Nível 3:** quando a consulta corresponder a uma operação documental elegível e independente de perfil, verificar se existe análise estruturada válida (modo, versões e todas as evidências dentro da validade).
   - **Nível 2:** ao acessar busca vetorial FAISS, validar o manifesto verificável e reaproveitar o índice compatível sem reconstruir nem duplicar.
   - **Nível 1:** ao executar verificação factual NLI, consultar cache de `(premissa, hipótese)` isolado por perfil/modo/modelo/revisão antes de invocar o modelo NLI.
2. **Garantias de segurança:**
   - Nenhum hit substitui validação de integridade, expiração ou compatibilidade de modo (`real` vs `simulado`).
   - Registrar métricas e eventos de observabilidade (`nivel`, `resultado=hit|miss|invalidado|expirado`, `proveniencia`) **sem** texto do usuário, fatos pessoais ou segredos.

---

## 5. Matriz de Cenários e Rastreabilidade com o Plano

| Cenário | Nível | Comportamento esperado | Tarefa |
|---|---|---|---|
| Hit NLI com mesma premissa/hipótese/modelo/revisão/perfil | N1 | Evita nova inferência; reaplica limiar atual | T08 |
| Miss NLI ao mudar texto, modelo, revisão, modo ou perfil | N1 | Recalcula e isola por perfil e modo | T08 |
| Falha técnica ou `INDISPONIVEL` no modelo NLI | N1 | Não persiste no cache | T08 |
| Concorrência em gravação NLI | N1 | Transação atômica sem corrupção nem erro | T08 |
| Manifesto FAISS válido (hashes + dimensão + vetorizador) | N2 | Reaproveita índice existente sem duplicar | T09 |
| Alteração de arquivo FAISS/JSON, dimensão ou versão | N2 | Invalida manifesto com erro acionável | T09 |
| Índice integral ausente | N2 | Valida caminho informado sem presumir download | T09 |
| Hit análise estruturada simétrica (`A+B` vs `B+A`) | N3 | Reaproveita com direção preservada nas evidências | T10 |
| Consulta direcional (`A -> B` vs `B -> A`) | N3 | Chaves distintas; não mistura direções | T10 |
| Expiração de evidência openFDA (>24h) | N3 | Invalida análise; se fonte indisponível, não usa vencido | T10 |
| Resposta personalizada / dependente de perfil | N3 | Rejeitada para cache compartilhado | T10 |
| Limite de armazenamento (500 MB) excedido | N1/N3 | Remove expirados primeiro, depois LRU, só em tabelas de cache | T08/T10 |
| Equivalência com e sem cache + hit/miss observável | N1–N3 | Mesmo resultado validado com métricas sem PII | T11/T12 |
# Revisão de segurança

O uso do Nível 3 no orquestrador está suspenso. A implementação anterior reutilizava respostas livres sem comprovar o escopo da pergunta, a independência do perfil e a versão das fontes. As regras abaixo descrevem o desenho pretendido e não devem ser interpretadas como funcionalidade atualmente habilitada. A retomada exige um contrato estruturado com proveniência e testes de isolamento e invalidação.
