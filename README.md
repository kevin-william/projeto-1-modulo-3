# Agente Cognitivo de Bulas Médicas e Interações Medicamentosas

> **Da ideia à prática:** um assistente multiagente construído com **LangChain** (`1.6.0`) e **LangGraph** (`1.3.3`) que consulta bulas médicas, verifica cada afirmação antes de responder e pede aprovação humana quando há conflito entre fontes.

Em vez de depender de um único modelo respondendo "de cabeça", o sistema divide o trabalho entre papéis especializados com estado explícito: um **supervisor** coordena a conversa, um **Agent Router** escolhe a fonte certa (`FAISS` / `Supabase PGVector`, `SQLite` somente leitura ou `openFDA`), um **pesquisador** (via protocolo **A2A 1.0**) reúne as evidências, um **verificador NLI** (`mDeBERTa-v3-base-mnli-xnli`) checa se a resposta é sustentada pelos trechos, um **auditor** confere fidelidade às instruções do usuário e um **consenso ponderado** decide se o texto pode ser publicado ou se precisa de revisão humana.

> **Aviso importante (uso acadêmico):** este projeto tem finalidade exclusivamente educacional e informativa. Ele não substitui orientação médica ou farmacêutica e **não deve ser usado com dados reais de saúde** — utilize sempre perfis sintéticos (a aplicação não possui controle de acesso para prontuários reais). No modo real, o contexto declarado do perfil sintético é enviado ao provedor do modelo configurado.

## Por onde começar?

- **Quero rodar o sistema completo com serviços reais (recomendado):** vá para [Configuração e Instalação](#configuração-e-instalação-dos-pré-requisitos-passo-a-passo) e em seguida siga o [BLOCO 2 — Modo Real](#bloco-2--como-rodar-de-verdade-modo-real--passo-a-passo-completo).
- **Quero apenas testar rapidamente sem chaves de API:** siga a instalação e vá para o [BLOCO 1 — Modo Simulado / Offline](#bloco-1--como-rodar-para-testes-modo-simulado--offline).
- **Quero reproduzir todos os testes manuais um a um:** consulte o [Roteiro de Reprodução Manual dos Testes](docs/roteiro_reproducao_testes.md).

## Sumário

1. [Configuração e Instalação dos Pré-requisitos](#configuração-e-instalação-dos-pré-requisitos-passo-a-passo)
2. [BLOCO 1 — Como Rodar para Testes (Modo Simulado / Offline)](#bloco-1--como-rodar-para-testes-modo-simulado--offline)
3. [BLOCO 2 — Como Rodar de Verdade (Modo Real / Passo a Passo Completo)](#bloco-2--como-rodar-de-verdade-modo-real--passo-a-passo-completo)
4. [Visão Geral da Arquitetura](#visão-geral-da-arquitetura)
5. [Mapa dos Cinco Cadernos](#mapa-dos-cinco-cadernos-competências-1-a-5)
6. [Decisões Técnicas e Evidências da Rubrica](#verificação-factual-coerência-e-equivalência-moderna)
7. [Artefatos de Entrega e Evidências](#artefatos-de-entrega-e-evidências)
8. [Solução Rápida de Problemas](#solução-rápida-de-problemas)

---

## Configuração e Instalação dos Pré-requisitos (Passo a Passo)

Este guia prepara o computador **uma única vez**. Depois disso, você poderá rodar tanto no modo real quanto no modo simulado sem repetir a instalação.

### Passo 1 — Conferir o que você precisa ter instalado

- **Sistema operacional:** Windows 10/11 (PowerShell — alvo principal do `requirements.lock.txt`) ou Linux/macOS
- **Python:** versão `3.12` (validado em `3.12.6`)
- **Git:** para clonar o repositório
- **Espaço em disco:** cerca de **1,5 GB livres** (~600 MB extras quando você baixar o modelo NLI local `mDeBERTa`)
- **Bibliotecas principais já fixadas:** `langchain==1.6.0`, `langchain-core==1.9.4`, `langchain-community==0.4.2`, `langgraph==1.3.3`, `langsmith==0.16.12`, `faiss-cpu==1.16.1`, `pydantic==2.14.4`, `httpx==0.29.0`, `streamlit==1.68.0`, `pytest==9.2.0`

No PowerShell, confirme a versão do Python:

```powershell
python --version
```

> **O que você deve ver:** algo como `Python 3.12.x`. Se aparecer outra versão, instale o Python 3.12 antes de seguir.

### Passo 2 — Clonar o repositório e entrar na pasta

```powershell
git clone <url-do-repositorio>
cd projeto-2-modulo-3-pos
```

### Passo 3 — Criar o ambiente virtual e instalar as dependências

Preparamos um script automático e idempotente (`scripts/preparar_ambiente.ps1`) que faz quatro coisas de uma vez: cria ou reutiliza a pasta `.venv`, instala todas as dependências nas versões exatas do projeto (incluindo PyTorch CPU), copia `.env.example` para `.env` se você ainda não tiver um, e inicializa o banco SQLite sem apagar dados existentes.

**No Windows (PowerShell — recomendado):**

```powershell
.\scripts\preparar_ambiente.ps1
```

> **Dica:** se quiser apenas revalidar `.venv`, `.env` e SQLite sem reinstalar pacotes, rode:
> ```powershell
> .\scripts\preparar_ambiente.ps1 --pular-instalacao
> ```

**No Linux / macOS:**

```bash
python3.12 scripts/preparar_ambiente.py --sem-lock
```

> **O que você deve ver ao final:** a pasta `.venv` criada, o arquivo `.env` disponível na raiz e o banco `dados\banco_medicamentos.sqlite3` pronto.

### Passo 4 — Preparar e validar os recursos locais

Antes de abrir a interface, este passo verifica a integridade do banco SQLite, valida o índice FAISS configurado no `.env`, sincroniza o catálogo de seleção de medicamentos e — quando `MODO_DE_VERIFICACAO_FACTUAL=real` — baixa e valida o modelo NLI local (`mDeBERTa-v3-base-mnli-xnli`) dentro de `saida/cache_huggingface`.

```powershell
# Prepara tudo conforme o seu .env (baixa o modelo NLI na primeira vez no modo real)
.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py

# Para apenas conferir depois, estritamente offline (sem downloads)
.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py --apenas-validar
```

> **Por que esse passo importa?** Durante o uso normal do modo real, o sistema bloqueia downloads automáticos (`local_files_only=True`) para evitar surpresas em tempo de execução. Se o modelo ainda não estiver em cache, ele avisa de forma clara e pede para você rodar o comando acima.

- **Se você só tem a amostra portátil:** mantenha `MODO_DO_INDICE_VETORIAL=amostra` (já vem no repositório) e, para validar sem NLI, use `--modo-verificacao simulado --modo-indice amostra`.
- **Se você tem o índice FAISS integral:** aponte a pasta em `CAMINHO_DO_INDICE_FAISS_INTEGRAL` no `.env` e defina `MODO_DO_INDICE_VETORIAL=integral`.
- **Catálogo de medicamentos:** o script atualiza automaticamente a tabela `catalogo_de_medicamentos_para_perfis`, preservando os medicamentos legados e qualquer item já vinculado a perfis ou conciliações.

### Passo 5 — Instalar recursos opcionais (se for usar)

Você só precisa destes dois comandos se quiser subir o **Agent Server (`langgraph dev`)** ou reproduzir a **comparação LangGraph vs. Google ADK**:

```powershell
# Para subir o Agent Server local (`langgraph dev`)
.\.venv\Scripts\python.exe -m pip install "langgraph-cli[inmem]==0.5.2"

# Para reproduzir a comparação LangGraph vs. Google ADK (isolado em pasta própria)
.\.venv\Scripts\python.exe -m pip install --target saida/ambiente_adk google-adk==2.17.1
```

### Passo 6 — Opcionais avançados (manutenção do lock e conciliação Anvisa)

<details>
<summary>Clique para expandir instruções opcionais de manutenção</summary>

- **Atualizar `requirements.lock.txt`:** após alterar versões em `requirements.txt` em Windows + Python 3.12 validado pela suíte, rode `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` e regenere o lock preservando `--extra-index-url https://download.pytorch.org/whl/cpu` no cabeçalho.
- **Conciliação offline com snapshot CSV da Anvisa:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py `
      --snapshot-anvisa caminho/para/DADOS_ABERTOS_MEDICAMENTOS.csv `
      --sha256-snapshot-anvisa <sha256_esperado> `
      --versao-snapshot-anvisa 2026-12-11
  ```
  A identificação automática exige `NUMERO_REGISTRO_PRODUTO` ativo e único; divergências entre `Ativo` e `Inativo` são marcadas como `ambiguo` e a promoção para a tabela clínica `medicamentos` permanece bloqueada sem revisão humana qualificada.

</details>

---

## BLOCO 1 — Como Rodar para Testes (Modo Simulado / Offline)

> **[MODO DE TESTES / SIMULADO — OFFLINE]**
> Use este bloco para validar o projeto, rodar a suíte automatizada, testar o Agent Server e navegar na interface Streamlit **sem chaves de API, sem custo e sem acesso à internet**.

### 1.1 Configurar o `.env` para testes offline

Mantenha os valores padrão copiados de `.env.example`:

```env
MODO_DE_EXECUCAO_DO_MODELO=simulado
MODO_DO_INDICE_VETORIAL=amostra
MODO_DA_API_EXTERNA=simulado
MODO_DE_VERIFICACAO_FACTUAL=simulado
BACKEND_DO_INDICE_VETORIAL=faiss
LANGSMITH_TRACING=false
```

*(Alternativamente, você pode sobrescrever temporariamente essas variáveis no próprio terminal PowerShell antes de subir os comandos abaixo.)*

### 1.2 Executar a suíte automatizada (`pytest`)

Por padrão (`pytest.ini`), testes marcados como `integracao_real` são excluídos automaticamente:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### 1.3 Subir a interface web Streamlit

```powershell
$env:MODO_DE_EXECUCAO_DO_MODELO='simulado'
$env:MODO_DE_VERIFICACAO_FACTUAL='simulado'
$env:MODO_DA_API_EXTERNA='simulado'
$env:MODO_DO_INDICE_VETORIAL='amostra'
$env:BACKEND_DO_INDICE_VETORIAL='faiss'
$env:LANGSMITH_TRACING='false'
.\.venv\Scripts\streamlit.exe run aplicacao_streamlit.py --server.port 8501
```

Abra **`http://localhost:8501`** no navegador. Fluxos rápidos para testar:
- **Consulta documental (FAISS):** *"Consulte a bula de etoricoxibe."*
- **Atalho cadastral do perfil:** *"quais são meus medicamentos cadastrados?"*
- **Memória de longo prazo (CoALA):** *"Tenho alergia a dipirona."* → confira a barra lateral e troque o perfil para verificar o isolamento.
- **Checkpoint humano (`interrupt` / `authorize` / `resume`):** marque **Revisar antes de publicar**, envie *"Consulte a bula de etoricoxibe."*, preencha revisor/justificativa e teste **Aprovar**, **Rejeitar** ou **Reverificar e publicar edição**.
- **Inspeção:** expanda **Inspeção de ferramentas, fontes e verificação** abaixo de cada resposta.

Para parar o servidor, pressione `Ctrl+C` no terminal.

### 1.4 Subir e validar o Agent Server local (`langgraph dev`)

Em **um terminal PowerShell (Terminal 1)**:

```powershell
$env:LANGSMITH_TRACING='false'
$env:MODO_DE_EXECUCAO_DO_MODELO='simulado'
$env:MODO_DE_VERIFICACAO_FACTUAL='simulado'
$env:MODO_DA_API_EXTERNA='simulado'
$env:MODO_DO_INDICE_VETORIAL='amostra'
$env:BACKEND_DO_INDICE_VETORIAL='faiss'
.\scripts\iniciar_agent_server_local.ps1 -Porta 2024
```

Em **outro terminal PowerShell (Terminal 2)**, valide `threads`, `runs`, delegação A2A e pausa/retomada de revisão:

```powershell
.\.venv\Scripts\python.exe -m scripts.validar_agent_server --url http://127.0.0.1:2024
```

### 1.5 Executar os scripts de avaliação e comparação multiagente

```powershell
# 1. Comparação ReAct vs. Plan-and-Execute
.\.venv\Scripts\python.exe -m avaliacao.comparar_arquiteturas_de_raciocinio

# 2. Demonstração de coordenação A2A (caso sustentado vs. contraditório)
.\.venv\Scripts\python.exe -m avaliacao.demonstrar_coordenacao

# 3. Avaliação multiagente em 3 granularidades (resposta, passo, trajetória)
.\.venv\Scripts\python.exe -m avaliacao.avaliar_multiagente

# 4. Linha de base offline (gera saida/relatorio_avaliacao_langsmith.json)
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith --modo-local

# 5. Comparação LangGraph vs. Google ADK (requer saida/ambiente_adk)
$env:PYTHONPATH=(Resolve-Path saida/ambiente_adk).Path
.\.venv\Scripts\python.exe -m avaliacao.comparar_agenttool_adk
Remove-Item Env:PYTHONPATH
```

### 1.6 Notas sobre perfis, histórico e busca

- Após alterar o `.env`, reinicie o Streamlit para carregar a nova configuração (variáveis de ambiente já definidas no processo têm precedência sobre o `.env`).
- Cada combinação de perfil, sessão e modo tem seu próprio histórico e painel de inspeção; fatos declarados ficam vinculados ao perfil.
- Na barra lateral, é possível selecionar qualquer perfil ou abrir **Novo usuário / perfil** para cadastrar perfis sintéticos com alergias, condições e múltiplos medicamentos selecionados do catálogo (`catalogo_de_medicamentos_para_perfis`).
- Todos os perfis têm finalidade exclusivamente sintética e acadêmica; não utilize dados reais de saúde.
- Na busca de bulas, o FAISS prioriza o nome completo normalizado e, quando necessário, aceita a substância-base sem formas salinas conhecidas. Cada referência informa o arquivo e, quando disponível, o `id_bula`.

### 1.7 Executar os cinco cadernos em modo simulado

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

## BLOCO 2 — Como Rodar de Verdade (Modo Real / Passo a Passo Completo)

> **[MODO REAL — EXECUÇÃO AO VIVO COM SERVIÇOS REAIS]**
> Use este bloco para executar a plataforma completa com **LLM real (OpenCode Go)**, **openFDA Drug Label ao vivo**, **verificação factual real com `mDeBERTa-v3-base-mnli-xnli`**, **busca vetorial no Supabase PGVector hospedado** (ou FAISS integral local de 25.924 trechos) e **observabilidade no LangSmith**. O sistema **nunca faz fallback silencioso** para o modo simulado: se faltar chave, cache ou índice, ele falha com mensagem explícita.

### Passo 2.1 — Conferir suas chaves e recursos antes de começar

Para rodar a experiência completa (sem nada simulado), separe estes itens:

| Item | Obrigatório? | Para que serve |
|---|---|---|
| `OPENCODE_GO_API_KEY` | **Sim** | Autentica as chamadas reais de LLM e *tool calling* (OpenCode Go). |
| Acesso à internet | **Sim** | Conecta com OpenCode Go, openFDA, Supabase, LangSmith e baixa o `mDeBERTa` na 1ª vez. |
| `SUPABASE_URL`, `SUPABASE_SECRET_KEY`, `SUPABASE_ACERVO` | Se usar `pgvector` | Conecta ao acervo de bulas hospedado no Supabase PGVector (25.924 trechos). |
| `CAMINHO_DO_INDICE_FAISS_INTEGRAL` | Se usar `faiss` | Aponta para a pasta local com `piloto_jev.faiss` + `piloto_jev_chunks.json`. |
| `LANGSMITH_API_KEY` (+ `LANGSMITH_WORKSPACE_ID` opcional) | Para *tracing* e avaliação | Registra execuções, datasets e experimentos no LangSmith. |

### Passo 2.2 — Configurar o arquivo `.env` para o Modo Real

Abra o `.env` na raiz do projeto (nunca versione o `.env` no Git) e preencha:

```env
# 1. Modelo de Linguagem Real (OpenCode Go)
MODO_DE_EXECUCAO_DO_MODELO=opencode_go
OPENCODE_GO_API_KEY=sua_chave_opencode_go_aqui
OPENCODE_GO_MODEL=minimax-m3
OPENCODE_GO_PROTOCOL=anthropic
OPENCODE_GO_BASE_URL=https://opencode.ai/inference/go/anthropic/v1

# 2. Banco SQLite e Vector Store (pgvector hospedado OU faiss local)
CAMINHO_DO_BANCO_SQLITE=dados/banco_medicamentos.sqlite3
MODO_DO_INDICE_VETORIAL=integral
BACKEND_DO_INDICE_VETORIAL=pgvector
CAMINHO_DO_INDICE_FAISS_AMOSTRA=dados/indice_vetorial_amostra
CAMINHO_DO_INDICE_FAISS_INTEGRAL=C:/caminho/para/diretorio_do_indice_integral

# 3. Supabase PGVector (necessario quando BACKEND_DO_INDICE_VETORIAL=pgvector)
SUPABASE_URL=https://<seu-projeto>.supabase.co
SUPABASE_SECRET_KEY=sb_secret_sua_chave_aqui
SUPABASE_ACERVO=integral-<hash-retornado-pelo-importador>

# 4. API Externa openFDA Drug Label ao vivo
MODO_DA_API_EXTERNA=real
URL_BASE_OPENFDA=https://api.fda.gov/drug/label.json
PORTA_DO_SERVICO_INTERNO=0

# 5. Verificacao Factual Real (mDeBERTa NLI local)
MODO_DE_VERIFICACAO_FACTUAL=real
MODELO_DE_INFERENCIA_NATURAL=MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
REVISAO_DO_MODELO_DE_INFERENCIA_NATURAL=8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c
DIRETORIO_DE_CACHE_DE_MODELOS=saida/cache_huggingface
LIMIAR_DE_VERIFICACAO_FACTUAL=0.75

# 6. Rastreamento e Avaliacao no LangSmith
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=sua_chave_langsmith_aqui
LANGSMITH_WORKSPACE_ID=
LANGSMITH_PROJECT=agente-bulas-interacoes
```

| Variável | Valor no Modo Real | Efeito no sistema |
|---|---|---|
| `MODO_DE_EXECUCAO_DO_MODELO` | `opencode_go` | Usa `AdaptadorChatOpenCodeGo` com chamadas reais de LLM e *tool calling*. |
| `BACKEND_DO_INDICE_VETORIAL` | `pgvector` ou `faiss` | Seleciona entre Supabase PGVector hospedado e índice FAISS local. |
| `MODO_DO_INDICE_VETORIAL` | `integral` (ou `amostra`) | Seleciona entre o acervo integral (25.924 trechos) e a amostra portátil. |
| `MODO_DA_API_EXTERNA` | `real` | Consulta `https://api.fda.gov/drug/label.json` em tempo real. |
| `MODO_DE_VERIFICACAO_FACTUAL` | `real` | Carrega `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (rev `8adb042d`) localmente. |
| `LANGSMITH_TRACING` | `true` | Envia traces do grafo, ferramentas e subgrafos ao LangSmith. |

### Passo 2.3 — Preparar o cache NLI e validar recursos antes de subir

Execute **uma vez** (ou sempre que alterar modelo/índice/acervo):

```powershell
# 1. Baixa/valida o modelo mDeBERTa (~560 MB), valida o SQLite e sincroniza o catalogo do FAISS
.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py

# 2. (Se usar BACKEND_DO_INDICE_VETORIAL=pgvector) Valida acesso e proveniencia no Supabase hospedado
.\.venv\Scripts\python.exe -m scripts.validar_supabase_hospedado
```

> **Resultado esperado:** mensagens `[OK]` para SQLite, índice FAISS, catálogo e `mDeBERTa`; no passo 2, `Escopo e proveniência validados.`

### Passo 2.4 — Abrir a interface web Streamlit e fazer sua primeira conversa real

1. Inicie o Streamlit apontando o cache local do Hugging Face:
   ```powershell
   $env:HF_HOME="saida/cache_huggingface"
   .\.venv\Scripts\streamlit.exe run aplicacao_streamlit.py --server.port 8501
   ```
2. Abra **`http://localhost:8501`** no navegador.
3. Olhe a barra lateral esquerda e confirme: **`Modo ativo: opencode_go`**.
4. Escolha um perfil sintético (**Ana Sintética** ou **Carlos Sintético**) — ou clique em **Novo usuário / perfil** para criar um do zero (sempre com dados sintéticos).
5. Experimente estas perguntas em sequência para ver cada camada trabalhando ao vivo:
   1. **Busca vetorial (Supabase PGVector ou FAISS integral):**
      > *"O que diz a bula sobre interação de etoricoxibe com varfarina?"*
   2. **Catálogo estruturado (SQLite somente leitura):**
      > *"Consulte na tabela do banco a interação registrada entre varfarina e ibuprofeno."*
   3. **API regulatória ao vivo (openFDA):**
      > *"Verifique na openFDA as advertências de sangramento da varfarina."*
   4. **Memória de longo prazo (CoALA):**
      > *"Tenho alergia a dipirona."*
      > *(Observe a barra lateral atualizar com `[Fato declarado]`; depois troque de perfil para confirmar que a memória não vaza para outro usuário.)*
   5. **Checkpoint humano (`interrupt` / `authorize` / `resume`):**
      Marque a caixa **Revisar antes de publicar**, envie uma consulta documental e veja o sistema pausar antes de responder. Preencha seu identificador de revisor, uma justificativa e teste **Aprovar publicação**, **Rejeitar proposta** ou **Reverificar e publicar edição**.
6. Abaixo de cada resposta, abra **Inspeção de ferramentas, fontes e verificação** para auditar qual ferramenta foi acionada, de onde veio cada trecho (`Supabase PGVector`, `SQLite`, `openFDA`, `FAISS`), o veredito NLI e a coerência lógica.
7. Quando quiser encerrar, pressione `Ctrl+C` no terminal.

> **Por que o primeiro turno demora alguns segundos a mais?** Porque o PyTorch carrega o modelo `mDeBERTa` na memória na primeira verificação real. A partir do segundo turno, as respostas ficam bem mais rápidas.

### Passo 2.5 — Subir o Agent Server (`langgraph dev`) no Modo Real

Com o `.env` configurado no Passo 2.2 e `langgraph-cli[inmem]==0.5.2` instalado:

**Terminal 1 (servidor):**
```powershell
$env:HF_HOME="saida/cache_huggingface"
.\scripts\iniciar_agent_server_local.ps1 -Porta 2024
```

**Terminal 2 (validação contra PGVector hospedado e revisão humana):**
```powershell
.\.venv\Scripts\python.exe -m scripts.validar_agent_server `
    --url http://127.0.0.1:2024 `
    --exigir-pgvector `
    --saida saida/validacao_agent_server_real.json
```

Para encerrar, pressione `Ctrl+C` no Terminal 1.

### Passo 2.6 — Rodar avaliações e tracing no Modo Real

```powershell
$env:HF_HOME="saida/cache_huggingface"

# A. Avaliação local com NLI real (mDeBERTa) + openFDA real
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith `
    --modo-local `
    --modo-verificacao-factual real `
    --modo-api-externa real `
    --caminho-saida saida/relatorio_avaliacao_nli_real_openfda.json

# B. Experimento remoto completo no LangSmith (OpenCode Go + openFDA + mDeBERTa)
.\.venv\Scripts\python.exe -m avaliacao.executar_avaliacao_langsmith `
    --modo-remoto `
    --modo-modelo opencode_go `
    --modo-api-externa real `
    --modo-verificacao-factual real `
    --caminho-saida saida/relatorio_avaliacao_langsmith_remoto.json

# C. Registrar trace real da consulta PGVector + pausa/retomada humana no LangSmith
.\.venv\Scripts\python.exe -m scripts.registrar_trace_producao_langsmith
```

### Passo 2.7 — Diagnosticar cada integração real isoladamente via `pytest`

```powershell
# 1. OpenCode Go autenticado
.\.venv\Scripts\python.exe -m pytest -m opencode_go -v

# 2. openFDA Drug Label ao vivo
.\.venv\Scripts\python.exe -m pytest -m openfda -v

# 3. Índice FAISS integral local (25.924 trechos)
.\.venv\Scripts\python.exe -m pytest -m faiss_integral -v

# 4. Modelo NLI mDeBERTa real em português
$env:HF_HOME="saida/cache_huggingface"
.\.venv\Scripts\python.exe -m pytest -m nli_real -v

# 5. Publicação de dataset e experimento no LangSmith
.\.venv\Scripts\python.exe -m pytest -m langsmith -v
```

### Passo 2.8 — Cadernos com integrações reais (opcional)

- **Caderno 02 (openFDA ao vivo):** defina `$env:MODO_DA_API_EXTERNA="real"` antes de abrir o Jupyter.
- **Caderno 04 (FAISS integral):** defina `$env:MODO_DO_INDICE_VETORIAL="integral"` e `$env:CAMINHO_DO_INDICE_FAISS_INTEGRAL="<caminho>"` para reproduzir o diagnóstico sobre os 25.924 trechos.

---

## Visão Geral da Arquitetura

A plataforma separa **orquestração**, **pesquisa**, **verificação factual**, **auditoria de instruções** e **decisão de publicação** em contratos tipados e subgrafos independentes:

```mermaid
flowchart LR
    UI["Streamlit / Agent Server"] --> ORQ["OrquestradorDeConversa"]
    ORQ --> SUP["Supervisor (StateGraph)"]
    SUP --> RT["Agent Router"]
    RT --> PESQ["Pesquisadores (A2A + AgentTool)"]
    PESQ --> VEC["FAISS / Supabase PGVector"]
    PESQ --> SQL["SQLite (read-only)"]
    PESQ --> FDA["openFDA"]
    PESQ --> COMP["Compor Proposta"]
    COMP --> VER["Verificador NLI (mDeBERTa)"]
    COMP --> AUD["Auditor (Instruction Fidelity)"]
    VER --> CONS["Consenso Ponderado (0.65 / 0.35)"]
    AUD --> CONS
    CONS -->|conflito ou revisao| HITL["Checkpoint Humano (interrupt / resume)"]
    CONS -->|aprovado ou limitacao| PUB["Publicação Estruturada"]
    HITL --> PUB
```

### Mapa de pastas

- `fonte/configuracao/`: configuração tipada de ambiente (`ConfiguracaoDoSistema`), contratos Pydantic de domínio (`contratos_de_dominio.py`) e nove protocolos neutros (`protocolos_de_dominio.py`) com inversão de dependências.
- `fonte/adaptadores/`: `AdaptadorChatOpenCodeGo` (protocolos Anthropic Messages e OpenAI via `httpx`), `AdaptadorModeloSimulado` (determinístico), `FabricaDeModelos` (sem fallback silencioso) e `VetorizadorCompativelComBulas` (`feature-hashing-bulas-1024d-v1`, calibrado contra os 4.174 vetores do índice integral com erro máximo `< 1e-5`).
- `fonte/cadeias/`: templates reutilizáveis (`PromptTemplate`, `ChatPromptTemplate`, PTCF + Few-Shot + Chain-of-Thought), parser estruturado JSON com recuperação limitada (`AnalisadorDeSaidaComRecuperacao`), composição imperativa (`@chain`), declarativa (`LCEL |`), paralela (`RunnableParallel`) e roteamento dinâmico.
- `fonte/observabilidade/`: `RegistradorDeExecucaoDoAgente` (`BaseCallbackHandler`) com latência, falhas e sanitização automática de segredos, eventos opcionais de progresso do turno (`EventoDeProgresso`, `AdaptadorCallbackDeProgresso`) independentes de interface e rastreamento thread-safe de hit/miss e proveniência dos dois níveis ativos de cache (`EventoDeCache`, `RastreadorDeCache`).
- `fonte/ferramentas/`: ferramentas determinísticas (`ferramentas_fixas.py`), semânticas (`ferramentas_semanticas.py`), cliente **openFDA Drug Label** (`ferramenta_api_externa.py`), serviço interno HTTP em loopback (`servico_interno_protocolo.py`), **Text-to-Query** somente leitura com `set_authorizer` (`ferramenta_consulta_sql.py`), busca vetorial FAISS com validação de manifesto verificável de Nível 2 (`ferramenta_busca_vetorial.py` + `fonte/cache/manifesto_indice_faiss.py`, sem duplicar o índice existente) e transformação Multi-Query (`transformador_de_consulta.py`).
- `fonte/memoria/`: gerenciamento de janela por poda (`trim_messages`) com sumarização incremental (`gerenciador_de_janela.py`), persistência transacional de perfis sintéticos e consulta ao catálogo de seleção de medicamentos (`repositorio_de_perfis.py`), extração e sincronização idempotente do catálogo de seleção a partir dos metadados FAISS validados por manifesto (`catalogo_medicamentos_faiss.py`), persistência atômica de turnos e listagem de sessões por perfil e modo (`repositorio_de_sessoes.py`, preservando sessões legadas sem prefixo `streamlit:<modo>:` sem expô-las quando o modo não é identificável), extração de fatos declarados (`fatos_declarados.py`), reconhecimento de intenção (`reconhecedor_de_intencao.py`) e memória de longo prazo CoALA isolada por perfil (`memoria_de_longo_prazo.py`).
- `fonte/cache/`: cache Nível 1 de decisões NLI isolado por perfil/modo (`cache_decisoes_nli.py`), validação do manifesto FAISS Nível 2 (`manifesto_indice_faiss.py`) e limite compartilhado de armazenamento (`limite_compartilhado.py`, controlado por `CACHE_LIMITE_MB`). O piloto experimental de cache Nível 3 foi removido na limpeza de entrega para manter o código mais simples e direto.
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

**Incidentes no acervo hospedado e evidência de tracing.** A gravação de lotes e a busca por medicamento retornaram HTTP 500 com `SQLSTATE 57014` em momentos distintos. O importador passou a retomar pelos identificadores faltantes e a reduzir o lote após timeout. Na busca, o plano genérico levou 22,7 s no `EXPLAIN ANALYZE`. A migração `202612190001_planejar_busca_pgvector_por_consulta.sql` faz a função planejar com o filtro de produto efetivo. Após a mudança, seis consultas repetidas via Data API passaram em até 0,344 s por chamada (`saida/validacao_regressao_timeout_pgvector.json`). A execução ponta a ponta do supervisor contra o Supabase PGVector hospedado após a correção foi rastreada no [projeto LangSmith `agente-bulas-interacoes`](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/projects/p/2f7fa1ca-7727-4e50-b619-2095935dff20) via `.\.venv\Scripts\python.exe -m scripts.registrar_trace_producao_langsmith`, gerando `saida/evidencia_tracing_pgvector_langsmith.json` (run `01a28c93-7b1a-7562-8649-74aac87e4c51` em 583,9 ms fim a fim, além da pausa/retomada de revisão humana nos runs `01a28c93-7cd0-741b-b3af-f2b2e0355cea` e `01a28c93-7e43-729b-9b75-f0e6f566a8ea`).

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

**Incidente observado no Agent Server.** No run local `01a2877e-922a-704b-8ff3-ed63f5aee735`, uma mudança de dependência na venv acionou o recarregamento automático. O servidor aceitou o run, mas a chamada de espera recebeu HTTP 500 porque o processo gRPC auxiliar deixou de aceitar conexões. A inicialização agora valida dependências e desabilita o recarregamento. A repetição da consulta normal e da pausa/retomada foi concluída e exportada em `saida/validacao_agent_server.json`. Somado ao incidente `SQLSTATE 57014` no Supabase PGVector hospedado (rastreado no LangSmith em `saida/evidencia_tracing_pgvector_langsmith.json`), o ciclo de diagnóstico, correção e tracing está evidenciado; a hospedagem gerenciada no LangSmith Cloud (plano Plus) permanece opcional.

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

Na versão anterior, a decisão inicial distinguia apenas escopo insuficiente de pesquisa, e consultas a SQLite e openFDA passavam colapsadas pelo mesmo nó `pesquisador`, sem validação de capacidade no cartão A2A. O experimento v2 preserva essa trajetória. No redesenho, o caso de catálogo percorre `rotear → pesquisador_catalogo → compor_resposta → verificador → auditor → consenso → publicar_resposta`, e o caso de openFDA passa por `pesquisador_regulatorio`, com a habilidade validada no Agent Card A2A antes do despacho. A função `rotear_consulta` em `fonte/agente/roteamento_documental.py` é intencionalmente determinística (em vez de um classificador por LLM) para garantir previsibilidade, auditabilidade de escopo e prevenção de alucinação de fonte em domínio clínico/regulatório; o experimento v4 (`bulas-supervisor-1d386d70`) evidencia o novo destino, a habilidade registrada e o consenso ponderado.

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

O PDF da entrega local fica em `saida/entrega/kevin_rodrigues_ai-agents_langgraph-multiagent.pdf`. A validação de deployment local (`langgraph.json`), o Supabase PGVector hospedado e o tracing no LangSmith (`agente-bulas-interacoes`) estão concluídos; permanecem apenas a gravação do vídeo de demonstração pelo aluno e, como opção externa, a publicação em hospedagem gerenciada (LangSmith Cloud plano Plus).

---

## Artefatos de Entrega e Evidências

- **Roteiro manual passo a passo de testes:** [docs/roteiro_reproducao_testes.md](docs/roteiro_reproducao_testes.md) (todos os cenários de CLI, Agent Server, Streamlit E2E e integrações reais).
- **Relatórios técnicos (locais em `saida/entrega/`, fora do Git):**
  - `kevin_rodrigues_ai-agents_langgraph-multiagent.pdf` (entrega multiagente atual);
  - `kevin_rodrigues_ai-agents_langchain-agents.pdf` (módulo anterior, fonte em `docs/relatorio_tecnico.md`).
- **Relatórios JSON exportados (locais em `saida/`, fora do Git):**
  - `avaliacao_multiagente_final_langsmith.json` (avaliação multiagente final em 3 granularidades — média `1.00`);
  - `evidencia_tracing_pgvector_langsmith.json` (tracing pós-correção do Supabase PGVector + pausa/retomada humana);
  - `validacao_supabase_hospedado.json` e `validacao_regressao_timeout_pgvector.json` (validação e correção `SQLSTATE 57014`);
  - `validacao_agent_server.json` (validação de `threads`, `runs`, A2A e retomada no Agent Server);
  - `comparacao_raciocinio.json` (ReAct vs. Plan-and-Execute), `demonstracao_coordenacao.json` (A2A sustentado vs. contraditório) e `comparacao_agenttool_adk.json` (LangGraph vs. Google ADK);
  - `relatorio_avaliacao_langsmith.json`, `relatorio_avaliacao_nli_real_openfda.json` e `relatorio_avaliacao_langsmith_remoto.json`.
- **Experimentos e projeto no LangSmith:**
  - [Experimento final `bulas-supervisor-1d386d70`](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/datasets/aa2f47e4-73e5-4662-90ed-721dc2cbcb71/compare?selectedSessions=9582e96c-0bdb-427e-96d9-ec7438a55ee5)
  - [Projeto de tracing `agente-bulas-interacoes`](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/projects/p/2f7fa1ca-7727-4e50-b619-2095935dff20)
  - [Experimento remoto módulo anterior `agente-bulas-avaliacao-353d36e5`](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/datasets/b214ae4c-f794-4c5e-b0ae-f3b3d501322c/compare?selectedSessions=f509b45b-aef2-4437-8f68-6f9613234966)
- **Vídeo de demonstração (Google Drive institucional):** pendente de gravação e envio pelo aluno.

---

## Solução Rápida de Problemas

| Sintoma | O que provavelmente aconteceu | Como resolver |
|---|---|---|
| `ErroDePreparacaoLocalDoModelo` | O modelo `mDeBERTa` ainda não foi baixado para o cache local configurado. | Rode `.\.venv\Scripts\python.exe scripts/preparar_recursos_locais.py` com acesso à internet e confira `DIRETORIO_DE_CACHE_DE_MODELOS`. |
| `langgraph.exe` não encontrado | O pacote opcional do Agent Server não foi instalado na `.venv`. | Rode `.\.venv\Scripts\python.exe -m pip install "langgraph-cli[inmem]==0.5.2"`. |
| Erro HTTP 401/403 ou falha de API remota | Chave ausente, expirada ou sem permissão no `.env`. | Revise `OPENCODE_GO_API_KEY`, `SUPABASE_SECRET_KEY` ou `LANGSMITH_API_KEY` no `.env` (o sistema nunca imprime o valor das chaves). |
| Alteração no `.env` não fez efeito no Streamlit | O servidor ainda está usando o contexto carregado na inicialização. | Pressione `Ctrl+C` e reinicie o Streamlit (lembrando que variáveis já definidas no terminal têm precedência sobre o `.env`). |
| `HTTP 409 Conflict` no Agent Server | Duas requisições concorrentes foram enviadas para a mesma `thread_id`. | Comportamento esperado (`multitask_strategy="reject"`): aguarde a execução atual terminar ou conclua a revisão pendente antes de enviar outra consulta. |
