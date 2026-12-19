# Agente Cognitivo de Bulas Médicas e Interações Medicamentosas

Assistente informativo de bulas médicas e interações medicamentosas construído com **LangChain** (`1.6.0`) e **LangGraph** (`1.3.3`), integrando chains estruturadas (`LCEL` e `@chain`), roteamento dinâmico, ferramentas determinísticas e semânticas, **openFDA Drug Label**, serviço interno HTTP em loopback, **Text-to-Query** somente leitura em SQLite, busca vetorial sobre índice **FAISS** existente com transformação Multi-Query, memória de curto e longo prazo (**CoALA**), verificação factual por inferência de linguagem natural (NLI com `mDeBERTa-v3-base-mnli-xnli`), validação de coerência lógica, interface **Streamlit** e avaliação sistemática de qualidade e trajetória no **LangSmith**.

> **Aviso informativo:** este projeto tem finalidade exclusivamente acadêmica e informativa. As respostas referenciam fontes consultadas e apresentam limitação explícita quando há evidência insuficiente, fonte indisponível ou conflito factual/lógico, não substituindo orientação médica ou farmacêutica.

Use apenas perfis e dados sintéticos: a aplicação não tem controle de acesso para dados reais de saúde. A verificação é automática e não garante a segurança de um medicamento. No modo real, o contexto declarado do perfil é enviado ao provedor do modelo.

Para começar sem credenciais, siga a preparação abaixo e depois o [modo simulado](#bloco-1--como-rodar-para-testes-modo-simulado--offline). As instruções de execução real, os comandos de avaliação e a descrição da arquitetura estão nas seções seguintes. As pendências da identificação de medicamentos estão na [auditoria de conciliação](docs/planos/contexto-perfil-validacao-medicamentos/auditoria_entregas.md).

---

## Requisitos de Ambiente

- **Sistema operacional:** Windows (PowerShell, alvo principal do lock) ou Linux/macOS
- **Python:** 3.12 (validado em Python 3.12.6)
- **Dependências diretas:** fixadas em `requirements.txt`
- **Lock reproduzível (Windows + Python 3.12):** `requirements.lock.txt` (inclui dependências transitivas e o índice oficial CPU do PyTorch para `torch==2.15.0+cpu`)
- **Versões principais validadas:** `langchain==1.6.0`, `langchain-core==1.9.4`, `langchain-community==0.4.2`, `langgraph==1.3.3`, `langsmith==0.16.12`, `faiss-cpu==1.16.1`, `pydantic==2.14.4`, `httpx==0.29.0`, `streamlit==1.68.0`, `pytest==9.2.0`

---

## Preparação Inicial do Ambiente (Comum aos Dois Modos)

No Windows (PowerShell), execute o comando idempotente de preparação (cria ou reutiliza `.venv`, sincroniza dependências a partir de `requirements.lock.txt`, cria `.env` se ausente e inicializa o SQLite preservando dados já existentes):

```powershell
.\scripts\preparar_ambiente.ps1
```

Para revalidar `.venv`, `.env` e o banco SQLite sem reinstalar pacotes:

```powershell
.\scripts\preparar_ambiente.ps1 --pular-instalacao
```

Em Linux/macOS (ou fora do lock de Windows/Python 3.12), use `requirements.txt` via `--sem-lock`:

```bash
python3.12 scripts/preparar_ambiente.py --sem-lock
```

### Atualização do arquivo de lock (`requirements.lock.txt`)

Após alterar versões em `requirements.txt` em um ambiente Windows + Python 3.12 limpo e validado pela suíte de testes, regenere o lock mantendo a diretiva `--extra-index-url https://download.pytorch.org/whl/cpu` no cabeçalho:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Atualize requirements.lock.txt preservando o cabecalho com --extra-index-url
```

*(O preparo de ambiente acima não baixa nem configura o modelo NLI local; para preparar e validar os recursos locais selecionados no `.env`, execute o passo abaixo.)*

### Preparação e validação dos recursos locais

Antes de executar a aplicação (especialmente no modo real), valide o banco SQLite, o índice FAISS e prepare previamente o modelo NLI no cache configurado (`DIRETORIO_DE_CACHE_DE_MODELOS`, padrão `saida/cache_huggingface`):

```powershell
# Preparar recursos conforme o .env (baixa e valida o modelo NLI quando MODO_DE_VERIFICACAO_FACTUAL=real)
.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py

# Validar estritamente offline (sem downloads)
.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py --apenas-validar
```

- **Espaço aproximado necessário:** ~560 MB para os pesos e tokenizador de `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (revisão fixada `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`).
- **Sem download automático na execução normal:** em tempo de execução (`MODO_DE_VERIFICACAO_FACTUAL=real`), `InferenciaPorModelo` carrega apenas arquivos locais (`local_files_only=True`). Se o modelo ou revisão não estiverem no cache configurado, a aplicação falha explicitamente com erro de preparação local (diferenciado de falhas de API remota) e orienta reexecutar `scripts/preparar_recursos_locais.py`.
- **Atualização de modelo/revisão:** altere `MODELO_DE_INFERENCIA_NATURAL` ou `REVISAO_DO_MODELO_DE_INFERENCIA_NATURAL` no `.env` e execute novamente `scripts/preparar_recursos_locais.py`.
- **Índice FAISS integral:** não possui origem de download automático; quando `MODO_DO_INDICE_VETORIAL=integral`, o script valida a existência e integridade de `piloto_jev.faiss` e `piloto_jev_chunks.json` no caminho configurado em `CAMINHO_DO_INDICE_FAISS_INTEGRAL` e sincroniza o catálogo de seleção de medicamentos no banco SQLite configurado. Caso ausente, informe o caminho correto ou utilize `MODO_DO_INDICE_VETORIAL=amostra`.
- **Catálogo de seleção de medicamentos para perfis (FAISS + legado SQLite):** `scripts/preparar_recursos_locais.py` (e a inicialização da barra lateral no Streamlit, sem reprocessar o JSON quando o manifesto validado não muda) sincroniza os valores válidos de `medicamento_normalizado` do índice configurado (`amostra` ou `integral`) na tabela `catalogo_de_medicamentos_para_perfis`, fazendo a união com os 10 medicamentos legados e preservando nomes já vinculados a perfis existentes. A tabela clínica `medicamentos` não recebe atributos clínicos fabricados e continua sendo usada exclusivamente pelas consultas SQL estruturadas. Em modo `amostra`, apenas os nomes presentes em `amostra_bulas_chunks.json` (somados aos legados) ficam disponíveis; em modo `integral`, são importados os nomes distintos do acervo configurado (podendo incluir nomes comerciais e variantes, sem validação clínica). Se o artefato estiver ausente ou o manifesto for inválido, o catálogo anterior íntegro (ou o legado) é preservado com aviso explícito na interface.
- **Conciliação offline de nomes com snapshot oficial da Anvisa:** a conciliação de nomes do catálogo de seleção com registros regulatórios ocorre exclusivamente de forma **offline** a partir de snapshot CSV autorizado (`DADOS_ABERTOS_MEDICAMENTOS.csv`), sem chamadas de rede em execução normal:
  ```powershell
  .\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py `
      --snapshot-anvisa caminho/para/DADOS_ABERTOS_MEDICAMENTOS.csv `
      --sha256-snapshot-anvisa <sha256_esperado> `
      --versao-snapshot-anvisa 2026-12-11
  ```
  A importação valida as colunas obrigatórias e calcula o SHA-256 dos bytes importados. Quando informado, o valor esperado é comparado ao hash calculado. A comprovação da origem depende da procedência do arquivo. Quando duas linhas da mesma chave divergem apenas entre `Ativo` e `Inativo`, a importação preserva as duas situações como evidência e classifica o vínculo como ambíguo. A identificação exige esclarecimento da fonte. Outras divergências na mesma chave interrompem a importação. A preparação calcula um resultado para cada item do catálogo enquanto o aplicativo continua consultando a versão ativa. O SQLite publica o novo snapshot e todos os resultados em uma única transação, após verificar a cobertura do catálogo. Uma interrupção preserva a publicação anterior.

  Cada item é publicado como `identificado`, `pendente`, `ambiguo` ou `sem_correspondencia`. A identificação automática exige um identificador regulatório verificável e único (`NUMERO_REGISTRO_PRODUTO` ativo). A revisão humana dos candidatos pode continuar após a publicação. Na troca de versão, as identificações anteriores são registradas como `desatualizado` no histórico e recebem um resultado para o novo snapshot. A leitura do perfil e do catálogo também considera o vencimento informado no registro. O seletor, o perfil e o contexto enviado ao agente exibem o estado de identificação regulatória, a fonte e a data. A avaliação de ingredientes e interações exige evidência clínica, inclusive para itens identificados. A promoção para a tabela clínica `medicamentos` permanece bloqueada enquanto faltarem atributos obrigatórios (`via_de_administracao`, `referencia_da_bula`) e revisão humana qualificada.
- **Solução de problemas:**
  - *Erro de preparação local (`ErroDePreparacaoLocalDoModelo`)*: execute `.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py` com acesso à rede e confira `DIRETORIO_DE_CACHE_DE_MODELOS`.
  - *Falha de API remota (OpenCode Go / openFDA / LangSmith)*: verifique conectividade e credenciais no `.env` (nunca registradas em logs).

---

## BLOCO 1 — Como Rodar para Testes (Modo Simulado / Offline)

> **[MODO DE TESTES / SIMULADO — OFFLINE]**
> Use este bloco para validar o projeto, rodar a suíte automatizada e testar a interface **sem chaves de API, sem custo e sem acesso à internet**. O sistema usa o modelo simulado determinístico, a amostra portátil FAISS (`dados/indice_vetorial_amostra/`), clientes simulados de API e verificador factual determinístico.

### 1.1 Configuração do `.env` para testes offline

Mantenha os valores padrão copiados de `.env.example`:

```env
MODO_DE_EXECUCAO_DO_MODELO=simulado
MODO_DO_INDICE_VETORIAL=amostra
MODO_DA_API_EXTERNA=simulado
MODO_DE_VERIFICACAO_FACTUAL=simulado
LANGSMITH_TRACING=false
```

### 1.2 Executar a suíte local de testes automatizados

Por padrão (`pytest.ini`), testes marcados como `integracao_real` são excluídos automaticamente:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 1.3 Executar a avaliação sistemática offline

Gera o relatório estruturado em `saida/relatorio_avaliacao_langsmith.json` com juiz semântico determinístico (`deterministico_simulado`):

```powershell
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith --modo-local
```

### 1.4 Subir a interface Streamlit em modo simulado

```powershell
.\.venv\Scripts\streamlit.exe run aplicacao_streamlit.py
```

No navegador (`http://localhost:8501`), o modo do modelo é definido por `MODO_DE_EXECUCAO_DO_MODELO=simulado` no `.env`.

Para consultar o próprio cadastro, pergunte, por exemplo, **“quais são meus medicamentos cadastrados?”**. A listagem é montada diretamente a partir do perfil sintético ativo, com as posologias informadas, e não representa uma avaliação clínica. Se nenhum medicamento estiver cadastrado, a resposta informa que não há declaração. Perguntas sobre interação, segurança ou outras questões clínicas seguem o fluxo de consulta às fontes e verificação; uma pergunta mista não usa o atalho cadastral.

No modo de verificação real, uma revisão fixa do modelo já existente no cache configurado pode ser lida no formato direto ou no subdiretório `hub` do Hugging Face. A execução normal continua sem baixar o modelo. Se a verificação estiver indisponível, confira os recursos locais com o fluxo de preparação acima; isso não significa ausência de risco nem confirmação clínica.

Na busca de bulas por medicamento, o FAISS prioriza o nome completo normalizado e, quando necessário, aceita a mesma substância-base ao remover formas salinas conhecidas. A busca trata associações e nomes de composição incerta pelo nome completo e evita inferir equivalência entre marca e princípio ativo. Bulas diferentes do mesmo nome podem contribuir com trechos. Cada referência informa o arquivo e, quando disponível, o `id_bula`. Perguntas gerais reconhecidas continuam podendo buscar no acervo sem escolher um produto. Se o FAISS indicar ausência, uma fonte consultada na mesma rodada pode fornecer evidência para o produto solicitado. A openFDA usa a tradução para inglês quando disponível e registra o termo consultado e os nomes devolvidos nos metadados.

Após alterar o `.env`, reinicie o Streamlit para carregar a configuração e recriar os contextos. Variáveis já definidas no ambiente do processo têm precedência sobre o arquivo `.env`.

Cada combinação de perfil, sessão e modo tem seu próprio histórico e painel de inspeção. Os fatos declarados continuam vinculados ao perfil. As sessões antigas gravadas antes da separação ficam preservadas no SQLite e deixam de aparecer no histórico por modo.

Na barra lateral, é possível selecionar qualquer perfil persistido no SQLite (exibido apenas pelo nome, sem expor dados clínicos) ou abrir o expansor **Novo usuário / perfil** para cadastrar novos perfis sintéticos com alergias e condições opcionais e uma lista opcional de múltiplos medicamentos contínuos (cada um com posologia própria opcional). Os medicamentos contínuos são selecionados exclusivamente do catálogo de seleção sincronizado no SQLite (`catalogo_de_medicamentos_para_perfis`, composto pela união dos nomes válidos extraídos do índice FAISS configurado com o catálogo legado), garantindo integridade referencial, busca por digitação no seletor e impedindo duplicatas no mesmo perfil. Caso a sincronização com o índice FAISS falhe (manifesto ausente/inválido ou arquivo indisponível), a barra lateral exibe aviso explícito e mantém utilizável a última versão sincronizada ou o catálogo legado. Os dados declarados do perfil sintético ativo (alergias, condições, medicamentos e posologias) são lidos em cada novo turno e enviados ao agente como contexto estruturado e delimitado (dados declarados não confiáveis, e não evidência clínica). Campos vazios ou textos padrão legados indicam ausência de informação (desconhecimento, não ausência clínica); conflitos entre o cadastro e declarações recentes no chat devem ser explicitados com pedido de esclarecimento; caso o perfil não exista ou a leitura falhe, o turno novo é interrompido sem responder como se o perfil estivesse vazio. No modo real (`MODO_DE_EXECUCAO_DO_MODELO=opencode_go`), esse bloco de contexto declarado do perfil sintético compõe o payload de mensagens enviado ao provedor do modelo, mantendo o cache compartilhado de nível 3 desativado e sem vazar os campos do perfil para logs, eventos de progresso, inspeções ou nomes de sessão. Todos os perfis têm finalidade exclusivamente sintética e acadêmica; a aplicação não possui controle de acesso e não deve ser utilizada com dados reais de saúde.

### 1.5 Executar os cinco cadernos em modo simulado

```powershell
foreach ($nb in @(
    "cadernos/01_cadeia_executavel_mvp.ipynb",
    "cadernos/02_agente_react_ferramentas_confiabilidade.ipynb",
    "cadernos/03_memoria_curto_longo_prazo_chatbot.ipynb",
    "cadernos/04_ferramentas_externas_sql_rag_diagnostico.ipynb",
    "cadernos/05_agente_integrador_verificacao_langsmith.ipynb"
)) {
    .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --output-dir saida/execucao_cadernos $nb
}
```

---

## BLOCO 2 — Como Rodar de Verdade (Modo Real / Demonstração ao Vivo)

> **[MODO REAL — EXECUÇÃO AO VIVO COM SERVIÇOS REAIS]**
> Use este bloco para executar o agente com o **modelo real (OpenCode Go)**, consultas ao vivo na **API pública openFDA Drug Label**, **verificação factual real com `mDeBERTa-v3-base-mnli-xnli`**, **índice FAISS integral (4.174 trechos)** e **rastreamento/experimentos no LangSmith**. O sistema **nunca faz fallback silencioso** para o modo simulado: se faltar chave de API ou arquivo do índice, ele falha com mensagem orientativa explícita.

### 2.1 Pré-requisitos do Modo Real

1. **Chave de API do OpenCode Go (`OPENCODE_GO_API_KEY`):** necessária para o modelo real (`MODO_DE_EXECUCAO_DO_MODELO=opencode_go`) e para o juiz *LLM-as-a-judge* real.
2. **Acesso à internet:** necessário para chamadas ao vivo à API pública **openFDA Drug Label** (`https://api.fda.gov/drug/label.json`), para o **OpenCode Go**, para o **LangSmith** e para o primeiro download dos pesos do modelo NLI (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`).
3. **Cache do modelo NLI (Hugging Face):** antes da primeira execução com `MODO_DE_VERIFICACAO_FACTUAL=real`, execute `.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py` para baixar previamente os pesos do `mDeBERTa` (~560 MB) em `DIRETORIO_DE_CACHE_DE_MODELOS` (padrão `saida/cache_huggingface`) e validar o carregamento offline. Durante a execução normal, downloads automáticos ficam bloqueados.
4. **Índice FAISS integral (opcional):** caso possua o índice completo (`piloto_jev.faiss` + `piloto_jev_chunks.json`, 4.174 trechos), informe o diretório em `CAMINHO_DO_INDICE_FAISS_INTEGRAL` e use `MODO_DO_INDICE_VETORIAL=integral`. Se não possuir o acervo integral nesta máquina, mantenha `MODO_DO_INDICE_VETORIAL=amostra` (amostra portátil incluída no repositório).
5. **Chave e workspace do LangSmith:** `LANGSMITH_API_KEY` precisa ter permissão de leitura e criação de datasets e experimentos. Se a API exigir a seleção explícita do workspace, informe seu ID em `LANGSMITH_WORKSPACE_ID`.

### 2.2 Configurar o arquivo `.env` para o Modo Real

Edite o `.env` na raiz do projeto (nunca versione o `.env` no Git):

```env
# 1. Modelo de Linguagem Real (OpenCode Go)
MODO_DE_EXECUCAO_DO_MODELO=opencode_go
OPENCODE_GO_API_KEY=sua_chave_opencode_go_aqui
OPENCODE_GO_MODEL=minimax-m3
OPENCODE_GO_PROTOCOL=anthropic
OPENCODE_GO_BASE_URL=https://opencode.ai/inference/go/anthropic/v1

# 2. Banco SQLite e Indice Vetorial FAISS
CAMINHO_DO_BANCO_SQLITE=dados/banco_medicamentos.sqlite3
# Use "integral" se tiver o indice completo em CAMINHO_DO_INDICE_FAISS_INTEGRAL; caso contrario, use "amostra"
MODO_DO_INDICE_VETORIAL=integral
CAMINHO_DO_INDICE_FAISS_AMOSTRA=dados/indice_vetorial_amostra
CAMINHO_DO_INDICE_FAISS_INTEGRAL=C:/caminho/para/diretorio_do_indice_integral

# 3. API Externa openFDA Drug Label ao vivo
MODO_DA_API_EXTERNA=real
URL_BASE_OPENFDA=https://api.fda.gov/drug/label.json
PORTA_DO_SERVICO_INTERNO=0

# 4. Verificacao Factual Real (mDeBERTa NLI local)
MODO_DE_VERIFICACAO_FACTUAL=real
MODELO_DE_INFERENCIA_NATURAL=MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
REVISAO_DO_MODELO_DE_INFERENCIA_NATURAL=8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c
LIMIAR_DE_VERIFICACAO_FACTUAL=0.75

# 5. Rastreamento e Avaliacao Remota no LangSmith
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=sua_chave_langsmith_aqui
LANGSMITH_WORKSPACE_ID=
LANGSMITH_PROJECT=agente-bulas-interacoes
```

#### Resumo das variáveis críticas do Modo Real

| Variável | Valor no Modo Real | Efeito no sistema |
|---|---|---|
| `MODO_DE_EXECUCAO_DO_MODELO` | `opencode_go` | Usa `AdaptadorChatOpenCodeGo` com chamadas reais de LLM e *tool calling*. |
| `OPENCODE_GO_API_KEY` | `<sua chave>` | Autentica no endpoint do OpenCode Go (falha explicitamente se vazia). |
| `OPENCODE_GO_PROTOCOL` | `anthropic` ou `openai` | Define o protocolo HTTP usado pelo adaptador. |
| `MODO_DA_API_EXTERNA` | `real` | Consulta o endpoint público `https://api.fda.gov/drug/label.json` em tempo real. |
| `MODO_DO_INDICE_VETORIAL` | `integral` (ou `amostra`) | Seleciona entre o acervo integral (4.174 trechos) e a amostra portátil. |
| `MODO_DE_VERIFICACAO_FACTUAL` | `real` | Carrega `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (rev `8adb042d`) para NLI real. |
| `LANGSMITH_API_KEY` | `<sua chave>` | Permite rastreamento e publicação de datasets/experimentos no LangSmith. |

### 2.3 Rodar a interface Streamlit no Modo Real (passo a passo)

1. No PowerShell, defina o diretório de cache do Hugging Face (para reaproveitar os pesos locais do `mDeBERTa`) e inicie o Streamlit:
   ```powershell
   $env:HF_HOME="saida/cache_huggingface"
   .\.venv\Scripts\streamlit.exe run aplicacao_streamlit.py
   ```
2. Abra o endereço exibido no terminal (normalmente `http://localhost:8501`).
3. O modo do modelo é definido por `MODO_DE_EXECUCAO_DO_MODELO=opencode_go` no `.env`; o modo ativo é exibido na interface.
4. Escolha um perfil sintético persistido (como **Ana Sintética** ou **Carlos Sintético**) ou cadastre um novo perfil sintético no expansor **Novo usuário / perfil** (com alergias/condições opcionais e múltiplos medicamentos selecionados do catálogo, cada um com posologia própria) e envie perguntas no chat. Exemplos para testar todas as fontes ao vivo:
   - **SQLite (Text-to-Query):** *"Consulte na tabela do banco a interação registrada entre varfarina e ibuprofeno."*
   - **openFDA ao vivo:** *"Verifique na openFDA as advertências de sangramento da varfarina."*
   - **FAISS (bulas):** *"O que diz a bula sobre interação de etoricoxibe com varfarina?"*
   - **Memória CoALA:** *"Tenho alergia a dipirona."* → observe a seção **Memórias de longo prazo** na barra lateral e depois troque o perfil para confirmar o isolamento.
5. Expanda **"Inspeção de ferramentas, fontes e verificação"** abaixo de cada resposta para ver as ferramentas acionadas, os estados, as origens e o resultado da verificação. Argumentos e retornos brutos ficam ocultos para reduzir a exposição de dados declarados; as referências e os trechos documentais permanecem acessíveis.

> **Dica de primeiro turno no modo real:** a primeira consulta após ativar `MODO_DE_VERIFICACAO_FACTUAL=real` pode levar alguns segundos extras enquanto o PyTorch carrega o modelo `mDeBERTa` em memória (ou baixa os pesos se o cache ainda não existir).

### 2.4 Rodar a avaliação sistemática no Modo Real

#### Opção A — Avaliação local com NLI real (`mDeBERTa`) + `openFDA` real (sem depender do LangSmith)

```powershell
$env:HF_HOME="saida/cache_huggingface"
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith `
    --modo-local `
    --modo-verificacao-factual real `
    --modo-api-externa real `
    --caminho-saida saida/relatorio_avaliacao_nli_real_openfda.json
```

#### Opção B — Experimento remoto completo no LangSmith (com NLI real + OpenCode Go + openFDA real)

Requer `LANGSMITH_API_KEY` válida (com permissão em `/datasets`) e `OPENCODE_GO_API_KEY` configuradas no `.env`:

```powershell
$env:HF_HOME="saida/cache_huggingface"
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith `
    --modo-remoto `
    --modo-modelo opencode_go `
    --modo-api-externa real `
    --modo-verificacao-factual real `
    --caminho-saida saida/relatorio_avaliacao_langsmith_remoto.json
```

*(Para publicar o experimento no LangSmith usando o modelo simulado + NLI real, sem consumir créditos do OpenCode Go, passe `--modo-modelo simulado` no comando acima.)*

### 2.5 Validar cada integração real isoladamente via `pytest`

Cada serviço real possui um marcador dedicado para diagnóstico isolado:

```powershell
# 1. Validar chamada autenticada real ao OpenCode Go (exige OPENCODE_GO_API_KEY)
.\.venv\Scripts\python.exe -m pytest -m opencode_go -v

# 2. Validar chamada HTTP ao vivo na API pública openFDA Drug Label
.\.venv\Scripts\python.exe -m pytest -m openfda -v

# 3. Validar o índice FAISS integral de 4.174 trechos (exige CAMINHO_DO_INDICE_FAISS_INTEGRAL)
.\.venv\Scripts\python.exe -m pytest -m faiss_integral -v

# 4. Validar o modelo NLI mDeBERTa real em português (sustentação, contradição, neutralidade)
$env:HF_HOME="saida/cache_huggingface"
.\.venv\Scripts\python.exe -m pytest -m nli_real -v

# 5. Validar publicação de dataset e experimento no LangSmith (exige LANGSMITH_API_KEY válida)
.\.venv\Scripts\python.exe -m pytest -m langsmith -v
```

### 2.6 Rodar os cadernos com integrações reais

- **Caderno 02 (openFDA ao vivo):** defina `$env:MODO_DA_API_EXTERNA="real"` antes de abrir o Jupyter para executar a consulta real à openFDA pelo agente.
- **Caderno 04 (diagnóstico FAISS integral):** defina `$env:MODO_DO_INDICE_VETORIAL="integral"` e `$env:CAMINHO_DO_INDICE_FAISS_INTEGRAL="<caminho>"` para reproduzir o diagnóstico sobre os 4.174 trechos.

---

## Arquitetura do Projeto

- `fonte/configuracao/`: configuração tipada de ambiente (`ConfiguracaoDoSistema`), contratos Pydantic de domínio (`contratos_de_dominio.py`) e nove protocolos neutros (`protocolos_de_dominio.py`) com inversão de dependências.
- `fonte/adaptadores/`: `AdaptadorChatOpenCodeGo` (protocolos Anthropic Messages e OpenAI via `httpx`), `AdaptadorModeloSimulado` (determinístico), `FabricaDeModelos` (sem fallback silencioso) e `VetorizadorCompativelComBulas` (`feature-hashing-bulas-1024d-v1`, calibrado contra os 4.174 vetores do índice integral com erro máximo `< 1e-5`).
- `fonte/cadeias/`: templates reutilizáveis (`PromptTemplate`, `ChatPromptTemplate`, PTCF + Few-Shot + Chain-of-Thought), parser estruturado JSON com recuperação limitada (`AnalisadorDeSaidaComRecuperacao`), composição imperativa (`@chain`), declarativa (`LCEL |`), paralela (`RunnableParallel`) e roteamento dinâmico.
- `fonte/observabilidade/`: `RegistradorDeExecucaoDoAgente` (`BaseCallbackHandler`) com latência, falhas e sanitização automática de segredos, eventos opcionais de progresso do turno (`EventoDeProgresso`, `AdaptadorCallbackDeProgresso`) independentes de interface e rastreamento thread-safe de hit/miss e proveniência dos três níveis de cache (`EventoDeCache`, `RastreadorDeCache`).
- `fonte/ferramentas/`: ferramentas determinísticas (`ferramentas_fixas.py`), semânticas (`ferramentas_semanticas.py`), cliente **openFDA Drug Label** (`ferramenta_api_externa.py`), serviço interno HTTP em loopback (`servico_interno_protocolo.py`), **Text-to-Query** somente leitura com `set_authorizer` (`ferramenta_consulta_sql.py`), busca vetorial FAISS com validação de manifesto verificável de Nível 2 (`ferramenta_busca_vetorial.py` + `fonte/cache/manifesto_indice_faiss.py`, sem duplicar o índice existente) e transformação Multi-Query (`transformador_de_consulta.py`).
- `fonte/memoria/`: gerenciamento de janela por poda (`trim_messages`) com sumarização incremental (`gerenciador_de_janela.py`), persistência transacional de perfis sintéticos e consulta ao catálogo de seleção de medicamentos (`repositorio_de_perfis.py`), extração e sincronização idempotente do catálogo de seleção a partir dos metadados FAISS validados por manifesto (`catalogo_medicamentos_faiss.py`), persistência atômica de turnos e listagem de sessões por perfil e modo (`repositorio_de_sessoes.py`, preservando sessões legadas sem prefixo `streamlit:<modo>:` sem expô-las quando o modo não é identificável), extração de fatos declarados (`fatos_declarados.py`), reconhecimento de intenção (`reconhecedor_de_intencao.py`) e memória de longo prazo CoALA isolada por perfil (`memoria_de_longo_prazo.py`).
- `fonte/cache/`: cache de decisões NLI isolado por perfil/modo e validação do manifesto FAISS. O reaproveitamento de análises no Nível 3 está suspenso até que seja possível comprovar independência de perfil, escopo e validade das fontes. `CACHE_LIMITE_MB` limita a soma estimada das entradas nas tabelas de cache; a exclusão de linhas não reduz necessariamente o tamanho físico do arquivo SQLite.
  O piloto de Nível 3 é habilitado explicitamente na montagem de um contexto de teste com `montar_contexto_da_interface(configuracao, habilitar_piloto_nivel_3=True)`. Ele compartilha apenas artefatos de bulas direcionais do FAISS e vincula cada entrada à versão do manifesto validado. A inicialização normal do Streamlit mantém o piloto desativado.
- `fonte/verificacao/`: verificação factual por NLI (`verificador_factual.py`, suportando substituto determinístico, `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` rev `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` e cache Nível 1 de decisões NLI em `fonte/cache/cache_decisoes_nli.py` isolado por perfil/modo) e guardrail de coerência lógica (`validador_de_coerencia.py`).
- `fonte/agente/`: ReAct em `StateGraph` e supervisor documental com subgrafos de pesquisa e verificação, integrados pelo `OrquestradorDeConversa`.
- `aplicacao_streamlit.py`: interface conversacional conectada exclusivamente ao `OrquestradorDeConversa`, com seleção e cadastro dinâmico de perfis sintéticos na barra lateral (múltiplos medicamentos do catálogo com posologia própria e rótulos sem dados clínicos), listagem e retomada de sessões salvas por perfil e modo (usando identificadores estáveis sem expor texto sensível), modo configurado no ambiente, botão de nova conversa, indicador de progresso ao vivo via fila de eventos no contexto da thread principal (`st.status`, sem porcentagens fictícias), painel de memórias de longo prazo, inspeção sanitizada de ferramentas e selo de verificação factual/lógica.
- `avaliacao/`: conjunto Ground Truth versionado (`1.0.0`), avaliadores compatíveis com LangSmith (`intermediate_step_correctness`, `corretude_semantica` e `verificacao_factual`) e executor CLI local/remoto.
- `scripts/`: inicialização idempotente do SQLite (`inicializar_banco_de_dados.py`) e geração da amostra portátil FAISS (`gerar_amostra_portatil_faiss.py`).
- `testes/`: suíte automatizada (`pytest`) com testes offline, 5 marcadores de integração real e dublês tipados em `testes/dubles/`.

---

## Mapa dos Cinco Cadernos (Competências 1 a 5)

| Caderno | Competência | Escopo Demonstrado |
|---|---|---|
| [cadernos/01_cadeia_executavel_mvp.ipynb](cadernos/01_cadeia_executavel_mvp.ipynb) | Competência 1 | Anatomia de agentes, maturidade, planejamento hierárquico, templates, saída JSON e comparação `@chain` vs. `LCEL`. |
| [cadernos/02_agente_react_ferramentas_confiabilidade.ipynb](cadernos/02_agente_react_ferramentas_confiabilidade.ipynb) | Competência 2 | Cadeias compostas, roteador dinâmico, prompt PTCF, callbacks, agente ReAct moderno (`create_agent`), confiabilidade e chamada à openFDA (`MODO_DA_API_EXTERNA=real` opcional). |
| [cadernos/03_memoria_curto_longo_prazo_chatbot.ipynb](cadernos/03_memoria_curto_longo_prazo_chatbot.ipynb) | Competência 3 | Memória de curto prazo (poda + resumo incremental), memória CoALA de longo prazo isolada por perfil, reconhecimento de intenção e chatbot multi-turno. |
| [cadernos/04_ferramentas_externas_sql_rag_diagnostico.ipynb](cadernos/04_ferramentas_externas_sql_rag_diagnostico.ipynb) | Competência 4 | Ferramentas fixas/semânticas, APIs externa e interna, Text-to-Query seguro em SQLite e diagnóstico antes/depois no índice FAISS (`MODO_DO_INDICE_VETORIAL=amostra` ou `integral`). |
| [cadernos/05_agente_integrador_verificacao_langsmith.ipynb](cadernos/05_agente_integrador_verificacao_langsmith.ipynb) | Competência 5 | Agente integrador único, equivalência moderna frente a `create_openai_tools_agent`/`AgentExecutor`/`RunnableWithMessageHistory`, verificação factual NLI/coerência e análise da avaliação sistemática por modo. |

---

## Verificação Factual, Coerência e Equivalência Moderna

O verificador factual utiliza a revisão fixada `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c` de [MoritzLaurer/mDeBERTa-v3-base-mnli-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli). Respostas sem evidências de ferramentas, com fonte indisponível, classificação neutra/contraditória ou reprovadas na coerência lógica são bloqueadas com mensagem explícita de limitação e não são promovidas à memória episódica.

O verificador pula cabeçalhos e introduções reconhecidos como puramente estruturais e verifica as afirmações da resposta. Quando trechos de uma mesma origem recebem classificações divergentes acima do limiar, a sustentação prevalece. Sustentação e contradição entre origens distintas bloqueiam a resposta por conflito entre fontes. Uma contradição acima do limiar também bloqueia a resposta quando falta sustentação.

O agente ReAct é um **Router** no espectro LLM Call, Chain e Router. Depois de cada chamada ao modelo, `tools_condition` examina a mensagem gerada e decide se o grafo executa ferramentas e volta ao modelo ou encerra o turno. O `ToolNode` aplica o escopo documental do turno e transforma falhas em retornos que o agente pode tratar. A compilação recebe um checkpointer e usa `MemorySaver` por padrão.

```mermaid
flowchart LR
    Inicio --> preparar[iniciar_turno] --> modelo
    modelo -->|pedido de ferramenta| ferramentas[ToolNode]
    ferramentas --> modelo
    modelo -->|resposta ou limite de chamadas| Fim
```

O [manifesto da linha de base](avaliacao/linha_de_base_langgraph.json) registra a avaliação anterior à reconstrução. Para reproduzir a comparação, execute o comando de avaliação local na revisão indicada no manifesto e na revisão atual e compare as métricas e ferramentas acionadas por caso.

No Streamlit, os checkpoints são persistidos em um SQLite separado, com o sufixo `.checkpoints.sqlite3` ao lado do banco configurado. A thread deriva do perfil autorizado, da sessão e do modo. O histórico visível usa os turnos confirmados no repositório de sessões, inclusive para conversas anteriores à instalação do checkpointer. A montagem local injeta `SqliteSaver`. A implantação gerenciada fornecerá seu próprio checkpointer na compilação do grafo.

### Plan-and-Execute

O grafo alternativo planeja subtarefas documentais, executa cada uma pelo mesmo ReAct e permite uma nova tentativa quando a fonte fica indisponível. Os resultados e referências permanecem vinculados à subtarefa. Reproduza a comparação offline com `.\.venv\Scripts\python.exe -m avaliacao.comparar_arquiteturas_de_raciocinio`.

| Caso simulado | ReAct | Plan-and-Execute |
|---|---|---|
| Busca simples | 1/1 consulta verificada, 1 chamada ao modelo | 1/1 consulta verificada, 1 chamada ao modelo |
| Vários pares | 0/2 consultas verificadas individualmente, 1 chamada ao modelo | 1/2 consultas verificadas, 2 chamadas ao modelo |
| Fonte indisponível | 0/1 consulta verificada, 1 chamada de ferramenta | 0/1 consulta verificada, 2 chamadas de ferramenta após a repetição |

O ReAct permanece como padrão para consultas simples. O planejamento explícito melhora a cobertura no caso composto ao separar o escopo dos pares, com custo adicional de chamadas e latência. Para a fonte indisponível, a tentativa extra mantém a limitação visível. O JSON da comparação registra latência, referências, resposta e cada tentativa. As medições locais dependem do ambiente.

### Cooperação entre pesquisador e verificador

O supervisor usa um workflow hierárquico. O subgrafo pesquisador executa o ReAct e publica uma minuta, retornos documentais e referências. O supervisor constrói a proposta a partir desse artefato e a delega ao subgrafo de verificação. O parecer contém a decisão, as evidências selecionadas e o texto que pode ser publicado. O histórico de mensagens do pesquisador e as etapas internas de validação ficam fora do estado compartilhado.

```mermaid
flowchart LR
    Supervisor --> Pesquisador --> Proposta --> Verificador --> Publicacao[Publicação]
    Supervisor -->|pares insuficientes| Verificador
```

Para inspecionar o efeito da coordenação, execute `.\.venv\Scripts\python.exe -m avaliacao.demonstrar_coordenacao`. O relatório local mostra a tarefa delegada, as fontes, a proposta, o parecer e a resposta publicada. No caso simulado sustentado, a proposta foi publicada sem alteração. No caso contraditório, a afirmação da proposta foi substituída por uma limitação.

| Critério para este projeto | LangGraph | AutoGen AgentChat |
|---|---|---|
| Despacho e contrato de estado | Arestas do grafo e estado tipado dão forma à passagem de tarefa, artefato e parecer. [Subgrafos](https://docs.langchain.com/oss/python/langgraph/use-subgraphs) | A equipe organiza a conversa e pode selecionar o próximo agente. O fluxo teria de adaptar os contratos à API de mensagens e equipe. [AgentChat Teams](https://microsoft.github.io/autogen/stable/reference/python/autogen_agentchat.teams.html) |
| Persistência e aprovação | Checkpoints por thread e `interrupt` com retomada suportam uma etapa explícita antes da publicação. [Persistência](https://docs.langchain.com/oss/python/langgraph/persistence) · [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) | `save_state` e `load_state` expõem o estado de agentes e equipes. O projeto precisaria mapear a gravação e a retomada ao ciclo da revisão documental. [Managing State](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/tutorial/state.html) |
| Observabilidade | O grafo usa os componentes LangChain já adotados e integra seus passos ao LangSmith. [Tracing](https://docs.langchain.com/langsmith/trace-with-langgraph) | A instrumentação da equipe pode exportar spans via OpenTelemetry. [Tracing and Observability](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/tracing.html) |

A escolha do LangGraph preserva o ReAct existente e representa diretamente a dependência observada no caso contraditório. A publicação consome o parecer do verificador como um artefato tipado. O comparativo de AutoGen é documental.

### Interoperabilidade A2A e aplicabilidade de ACP

O Streamlit usa o SDK A2A 1.0 para descobrir a habilidade do pesquisador por Agent Card, enviar a tarefa por JSON-RPC e receber o artefato. O transporte ASGI interno executa as rotas do SDK no mesmo processo, sem abrir uma porta. O relatório de `avaliacao.demonstrar_coordenacao` registra a habilidade, os identificadores de tarefa e contexto, os estados observados e o identificador do artefato. Uma falha do pesquisador encerra a tarefa e gera uma limitação na resposta. [Especificação A2A](https://a2a-protocol.org/latest/specification/)

ACP não se aplica à execução atual. O supervisor delega a um componente do próprio serviço, sem negociação comercial, carteira, custódia, remuneração ou liquidação entre as partes. Eventuais custos de API pertencem à conta operadora e não constituem pagamento entre agentes. A prestação contratada de um serviço de pesquisa por um agente externo, com preço acordado e entrega verificável, seria uma interação a ser reavaliada.

O modo estruturado da conversa entrega `RespostaDaConsulta`, com texto, referências selecionadas, limitações, sinal de verificação e estado de revisão. O Streamlit acompanha os eventos emitidos pelo grafo na delegação, no retorno da pesquisa e na composição, além dos eventos de verificação e persistência do turno. O histórico de sessões antigas continua recuperável como texto.

Quando a verificação encontra conflito entre fontes, o supervisor pausa antes da publicação. A tela exibe a proposta, a limitação e as referências. O revisor pode aprovar a publicação da limitação, rejeitar a proposta ou enviar uma edição à verificação automática. O identificador, a justificativa e o horário da decisão ficam no checkpoint. A retomada usa a mesma thread. Uma segunda consulta nessa thread é rejeitada enquanto a execução estiver ativa ou aguardando revisão.

### Governança do fluxo documental

| Risco no fluxo | Controle e evidência | Responsável |
|---|---|---|
| Autonomia excessiva ao usar dados de outro escopo | O contexto da consulta limita as fontes e pares aceitos, e a consulta SQL é somente leitura. Os testes de perfil, sessão e escopo verificam o isolamento. | Operador da aplicação mantém os limites e revisa incidentes de escopo. |
| Um documento tentar instruir o agente | O nó de ferramentas isola trechos que contêm padrões explícitos de instrução ao agente. Um teste com fonte sintética demonstra a retirada do trecho e a preservação do restante. O turno emite o diagnóstico `evidencia_quarentenada`. | Operador da ingestão e do supervisor revê fontes sinalizadas. |
| Uma proposta apresentar certeza sem evidência ou diante de conflito | O verificador limita a publicação. Conflito entre fontes abre revisão e uma edição humana passa novamente pela verificação. Os testes de coordenação e checkpoint mostram esses desfechos. | O verificador registra a decisão automatizada. O revisor humano registra autoria e justificativa da intervenção. |

O filtro documental usa padrões explícitos. Paráfrases podem passar pelo filtro, de modo que o escopo, a verificação independente e a revisão continuam necessários. Use dados sintéticos na avaliação e nas evidências que serão compartilhadas.

### Recuperação de bulas no Supabase

1. Aplique a [migração PGVector](supabase/migrations/202612180001_bulas_pgvector.sql) e, em seguida, a [migração de planejamento da busca](supabase/migrations/202612190001_planejar_busca_pgvector_por_consulta.sql) no projeto Supabase. As tabelas e as funções ficam restritas ao `service_role`.
2. Configure `SUPABASE_URL` com a URL HTTPS do projeto e `SUPABASE_SECRET_KEY` com uma chave secret `sb_secret_...`. O backend também lê `SUPABASE_SERVICE_ROLE_KEY` para projetos com a chave JWT legada. [Chaves da API Supabase](https://supabase.com/docs/guides/getting-started/api-keys)
3. Importe um índice FAISS com manifesto válido usando `.\.venv\Scripts\python.exe -m scripts.importar_bulas_pgvector dados/indice_vetorial_amostra --modo amostra`. Para o acervo integral, informe seu diretório e `--modo integral`.
4. Informe a versão de `SUPABASE_ACERVO` exibida pelo importador e selecione `BACKEND_DO_INDICE_VETORIAL=pgvector`. Mantenha `MODO_DO_INDICE_VETORIAL` igual ao modo do acervo importado.
5. Execute `.\.venv\Scripts\python.exe -m scripts.validar_supabase_hospedado`. O relatório em `saida/validacao_supabase_hospedado.json` registra a recuperação com proveniência e o caso sem correspondência.

O acervo fica disponível após a confirmação da contagem importada. A identidade da versão deriva dos hashes dos vetores e metadados, e a reimportação usa a mesma chave por trecho. A consulta usa produto interno e reaproveita os filtros documentais e a proveniência da busca local. Para reproduzir offline, mantenha `BACKEND_DO_INDICE_VETORIAL=faiss`. [PGVector no Supabase](https://supabase.com/docs/guides/database/extensions/pgvector)

**Validação hospedada.** A publicação integral confirmou 25.924 trechos, e a reimportação encontrou zero faltantes. A busca de etoricoxibe retornou referências PGVector com `id_bula`, e o caso sem correspondência retornou ausência de dados. O grafo local também recuperou referências hospedadas com delegação A2A e retomou a mesma consulta após uma aprovação simulada. Os relatórios locais estão em `saida/validacao_supabase_hospedado.json` e `saida/validacao_grafo_local_pgvector.json`.

**Incidentes no acervo hospedado.** A gravação de lotes e a busca por medicamento retornaram HTTP 500 com `SQLSTATE 57014` em momentos distintos. O importador passou a retomar pelos identificadores faltantes e a reduzir o lote após timeout. Na busca, o plano genérico levou 22,7 s no `EXPLAIN ANALYZE`. A migração faz a função planejar com o filtro de produto efetivo. Após a mudança, seis consultas repetidas via Data API passaram em até 0,344 s por chamada. As medições locais estão em `saida/validacao_regressao_timeout_pgvector.json`.

### Agent Server

O [manifesto LangGraph](langgraph.json) exporta o assistente `supervisor_documental`. A fatia usa perfis sintéticos, delegação A2A e os mesmos componentes de pesquisa e verificação do Streamlit. A autorização da publicação é interrompida e retomada no runtime do servidor. Clientes devem usar `multitask_strategy=reject` para submissões na mesma thread.

```powershell
.\.venv\Scripts\python.exe -m pip install "langgraph-cli[inmem]==0.5.2"
$env:LANGSMITH_TRACING="false"
$env:BACKEND_DO_INDICE_VETORIAL="faiss"
.\scripts\iniciar_agent_server_local.ps1
# Em outro terminal
.\.venv\Scripts\python.exe -m scripts.validar_agent_server
```

O comando grava os identificadores de threads e runs em `saida/validacao_agent_server.json`. Para a implantação gerenciada, use o manifesto e configure no serviço os modos de execução, o backend PGVector e as variáveis do LangSmith. Os metadados permitem correlacionar o run com a tarefa devolvida pelo pesquisador. A configuração do manifesto oculta entradas e saídas no LangSmith. O servidor local em memória destina-se à validação. [Agent Server local](https://docs.langchain.com/oss/python/langgraph/local-server) · [Estrutura de implantação](https://docs.langchain.com/oss/python/langgraph/application-structure)

Para publicar a revisão no LangSmith Cloud, habilite a hospedagem de **Agent Servers** em uma organização com plano Plus ou superior e use uma credencial com permissão de deploy no workspace. Preencha `LANGGRAPH_HOST_API_KEY` se essa credencial for diferente da usada nas avaliações. O publicador usa `LANGSMITH_WORKSPACE_ID` para selecionar o workspace, salvo quando `LANGSMITH_TENANT_ID` já indicar outro destino. O comando empacota o commit `HEAD` e usa apenas o acervo e a chave do Supabase, os modos simulados e as opções de tracing como configuração do servidor. O Cloud fornece a credencial de tracing do deployment. [Criar um Agent Server no Cloud](https://docs.langchain.com/langsmith/deploy-to-cloud)

```powershell
.\.venv\Scripts\python.exe -m scripts.publicar_agent_server --nome bulas-supervisor-rubrica
.\.venv\Scripts\python.exe -m scripts.validar_agent_server --url https://<agent-server> --autenticar --exigir-pgvector --saida saida/validacao_agent_server_hospedado.json
```

Use a URL fornecida pelo deploy. Se a chave de acesso aos runs for própria, configure `LANGGRAPH_API_KEY` no `.env`. Para a validação local com FAISS, use o comando anterior de loopback sem essas opções.

**Incidente observado em desenvolvimento.** No run local `01a2877e-922a-704b-8ff3-ed63f5aee735`, uma mudança de dependência na venv acionou o recarregamento automático. O servidor aceitou o run, mas a chamada de espera recebeu HTTP 500 porque o processo gRPC auxiliar deixou de aceitar conexões. A inicialização agora valida dependências e desabilita o recarregamento. A repetição da consulta normal e da pausa/retomada foi concluída e exportada em `saida/validacao_agent_server.json`. A evidência de incidente da implantação gerenciada permanece pendente.

### Avaliação do supervisor multiagente

Execute `.\.venv\Scripts\python.exe -m avaliacao.avaliar_multiagente` para avaliar seis casos sintéticos. Os avaliadores medem a resposta publicada, os passos de cada papel e a trajetória observada dos nós e da tarefa A2A. Os casos incluem contradição, evidência ausente, fonte indisponível e retomada após uma decisão simulada de revisão humana.

A avaliação da arquitetura final usou os componentes simulados e obteve média 1,00 nas três granularidades. O arquivo local é `saida/avaliacao_multiagente_final_langsmith.json`. Para registrar uma nova execução, use `--remoto --saida` com outro caminho. O experimento v2 permanece como referência anterior ao redesenho. [Experimento final bulas-supervisor-1d386d70](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/datasets/aa2f47e4-73e5-4662-90ed-721dc2cbcb71/compare?selectedSessions=9582e96c-0bdb-427e-96d9-ec7438a55ee5) · [Experimento v2](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/datasets/9d811146-ef3b-452c-8443-cf93354c3d2a/compare?selectedSessions=a127129f-e106-4c93-972c-2e697717f6a2)

### Auditoria dos padrões de coordenação

| Mecanismo | Padrão e evidência |
|---|---|
| Seleção de especialista | **Agent Router.** A decisão tipada inclui capacidade, destino e motivo. O registro distingue busca documental, catálogo, consulta regulatória e escopo insuficiente. A capacidade selecionada é validada no cartão A2A e enviada na mensagem. |
| Delegação e composição | **Supervisor.** O grafo pai recebe a tarefa, incorpora o artefato de pesquisa e publica a resposta produzida pelo fluxo de verificação. |
| Estado e permissões de escrita | **Supervisor.** O estado compartilhado é o canal de trabalho do grafo pai. O pesquisador devolve evidências e a minuta, e o verificador devolve o parecer. As mensagens internas permanecem no especialista. |
| Divergência e escalonamento | **Consenso ponderado.** O verificador avalia sustentação factual e o auditor avalia fidelidade às instruções. O supervisor usa os votos para liberar, limitar ou encaminhar à revisão humana. A decisão fica vinculada ao checkpoint. |

Na versão anterior, a decisão inicial distinguia escopo insuficiente de pesquisa, e consultas a SQLite e openFDA passavam pelo mesmo nó `pesquisador`. O experimento v2 preserva essa trajetória. No redesenho, o caso de catálogo percorre `rotear → pesquisador_catalogo → compor_resposta → verificador → publicar_resposta`; o caso de openFDA passa por `pesquisador_regulatorio`. A execução v3 permite inspecionar o novo destino e a habilidade registrada.

O auditor recebe a consulta, a proposta e as fontes do pesquisador. Ele verifica, entre outros pontos, a exclusividade de uma fonte solicitada e a reprodução de instruções externas. O auditor emite seu voto sem ler o parecer NLI. O peso factual é 0,65 e o peso de fidelidade é 0,35, com limiar de publicação de 0,80. Se o auditor vetar uma proposta aprovada pelo verificador, ela fica em revisão quando o checkpoint está habilitado. Se o parecer factual já limita a resposta, sua limitação é preservada, incluindo revisão ante conflito entre fontes. No caso sintético contraditório, o auditor aprovou o escopo e o verificador rejeitou a sustentação. A pontuação registrada foi 0,35. Há também um teste em que uma proposta factualmente sustentada recebe veto por usar uma fonte fora da instrução do usuário.

### Especialistas encapsulados como AgentTool

Na linha de base, a construção do contexto, as chamadas de ferramenta, a produção da minuta e as regras de publicação passavam pelo mesmo turno do integrador. Uma falha entre a busca e a verificação exigia repetir o turno e dificultava atribuir a origem do desvio. A hierarquia final dá ao supervisor aplicabilidade de rota e decisão de publicação, enquanto a pesquisa, a verificação e a auditoria têm contratos próprios de AgentTool. A pesquisa devolve um identificador que o supervisor compara à tarefa delegada. A falha A2A tem um desfecho documentado, e a revisão humana retoma o ponto correspondente no grafo.

| Critério | LangGraph e AgentTool local | Google ADK 2.17.1 e AgentTool do SDK |
|---|---|---|
| Contrato do auditor | Entrada e saída Pydantic validadas na fronteira da ferramenta. | O agente encapsulado recebe a mesma entrada em JSON e devolve o voto ao supervisor por `AgentTool.run_async`. |
| Estado e sessão | O supervisor compartilha apenas o contrato da chamada. Checkpoints e revisão pertencem ao grafo pai. | O SDK abre uma sessão aninhada temporária para o agente encapsulado. A revisão pertence ao fluxo pai. |
| Evidência executável | Aprovação de escopo, veto por fonte incorreta e erro de contrato. | Os mesmos três retornos foram verificados com um runner em memória. |
| Integração | Reusa os modelos, ferramentas, checkpoints e tracing LangSmith já adotados pelo projeto. | Usa um runner e ciclo de sessão próprios. A comparação foi executada com o mesmo auditor determinístico, sem credenciais de modelo. |

A decisão de manter LangGraph considera a integração já comprovada com checkpoints e com os runs da aplicação. A comparação de latência é local e inclui a carga inicial do SDK, por isso os tempos são apresentados como observações da execução.

```powershell
.\.venv\Scripts\python.exe -m pip install --target saida/ambiente_adk google-adk==2.17.1
$env:PYTHONPATH=(Resolve-Path saida/ambiente_adk).Path
.\.venv\Scripts\python.exe -m avaliacao.comparar_agenttool_adk
Remove-Item Env:PYTHONPATH
```

### Demonstração para a entrega multiagente

No Streamlit simulado, selecione um perfil sintético, marque **Revisar antes de publicar** e envie uma consulta documental, por exemplo **Consulte a bula de etoricoxibe.** A interface mostra a delegação A2A, o retorno da pesquisa e a proposta. Preencha o identificador do revisor e a justificativa para retomar o mesmo turno. Para evidenciar o efeito de um parecer contraditório, execute `.\.venv\Scripts\python.exe -m avaliacao.demonstrar_coordenacao`.

O PDF da entrega local fica em `saida/entrega/kevin_rodrigues_ai-agents_langgraph-multiagent.pdf`. Estão pendentes a implantação gerenciada, o trace de incidente em um run gerenciado e a gravação institucional com participação do aluno.

---

## Artefatos de Entrega e Evidências

- **Relatório técnico ABNT (local, fora do Git):** `saida/entrega/kevin_rodrigues_ai-agents_langchain-agents.pdf` (fonte em `docs/relatorio_tecnico.md`).
- **Roteiro do vídeo de demonstração (local, fora do Git):** `docs/roteiro_video_demonstracao.md`.
- **Relatórios de avaliação exportados (locais, fora do Git):**
  - `saida/relatorio_avaliacao_langsmith.json` (modo `simulado_local` + juiz `deterministico_simulado`);
  - `saida/relatorio_avaliacao_nli_real_openfda.json` (modo `hibrido_local`, com **NLI real `mDeBERTa` + openFDA real**, agente e juiz simulados).
- **Experimento remoto no LangSmith:** [agente-bulas-avaliacao-353d36e5](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/datasets/b214ae4c-f794-4c5e-b7a4-27d990301bb0/compare?selectedSessions=f509b45b-aef2-4437-8f68-6f9613234966). O Workspace 1 recebeu os seis casos do dataset acadêmico, com NLI e openFDA reais, agente e juiz simulados. O relatório está em `saida/relatorio_avaliacao_langsmith_remoto.json`.
- **Vídeo de demonstração (Google Drive institucional):** pendente de gravação e publicação pelo aluno. O link será incluído após validação do acesso.

---

## Homologação da Próxima Versão (Simulado vs. Real)

### Verificações automatizadas offline (sem credenciais nem rede)

```powershell
# 1. Preparo idempotente do ambiente e validacao dos recursos locais (modo simulado)
.\scripts\preparar_ambiente.ps1 --pular-instalacao
.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py --apenas-validar --modo-verificacao simulado --modo-indice amostra

# 2. Suíte de regressão offline (inclui preparo, sessões, progresso e caches; nível 3 permanece suspenso)
.\.venv\Scripts\python.exe -m pytest -q
```

### Verificações manuais que exigem rede, downloads ou credenciais reais

1. **Preparo do modelo NLI real (requer acesso à internet no build, ~560 MB):**
   ```powershell
   .\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py --modo-verificacao real
   ```
   Em seguida, validar o carregamento estritamente offline (`--apenas-validar`) e executar `.\.venv\Scripts\python.exe -m pytest -m nli_real -v`.
2. **Serviços remotos (requerem credenciais no `.env` e rede):** `pytest -m opencode_go -v`, `pytest -m openfda -v` e `pytest -m langsmith -v`.
3. **Índice FAISS integral (opcional, artefato local externo):** informar `CAMINHO_DO_INDICE_FAISS_INTEGRAL`, executar `scripts/preparar_recursos_locais.py --modo-indice integral` para gerar/validar `piloto_jev_manifesto.json` e rodar `pytest -m faiss_integral -v`.
