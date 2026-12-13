# Plano da próxima versão: preparação, sessões, progresso e cache

**Estado:** planejamento. Nenhuma das funcionalidades abaixo está implementada por este documento.

**Execução:** [índice das 12 tarefas atômicas](tarefas/index.md), com dependências, commits e critérios de aceite.

**Base:** branch `codex/proxima-versao-melhorias`, criada a partir de `codex/versao-definitiva-1-entrega`. A publicação das branches depende da definição do repositório remoto. Este plano pode ser revisado antes do início da implementação.

## Objetivo e escopo

Preparar previamente os recursos locais da aplicação, permitir a retomada de conversas, mostrar o andamento real das consultas e reutilizar processamento válido em três níveis, tomando como referência o projeto `projeto-1-modulo-3-pos`.

Os serviços remotos escolhidos na configuração continuam precisando de rede e credenciais durante o uso. O build prepara dependências e artefatos locais; não transforma OpenCode Go, openFDA ou LangSmith em serviços locais.

## Diagnóstico da base

- `requirements.txt` contém limites mínimos em muitas dependências, sem lock completo. O modelo NLI é carregado sob demanda por `InferenciaPorModelo`, o que pode provocar download no primeiro uso.
- A aplicação possui amostra FAISS portátil. O índice integral é um artefato externo que precisa existir no caminho configurado; o projeto não informa uma origem de download para ele.
- `RepositorioDeSessoesSqlite` grava turnos por perfil e sessão e recupera mensagens por identificador. A interface usa esse identificador, mas não oferece uma lista de sessões salvas.
- O orquestrador executa o agente e depois verifica e persiste o resultado. Há callbacks para ferramentas e um observador da interface, mas eles precisam ser avaliados para transmitir eventos ao vivo sem expor detalhes internos.
- O projeto de referência possui caches de decisões Jev, preparo/índice e análises/pares. O fluxo atual não possui uma etapa Jev equivalente: é necessário mapear as responsabilidades antes de adaptar o desenho.

## 1. Build e preparação dos recursos

### Entregas

1. Inventariar dependências Python, versão suportada do Python, arquivos de dados, modelo e tokenizador NLI, índices FAISS e configuração necessária para cada modo.
2. Definir versões reproduzíveis das dependências, incluindo transitivas, em um lock compatível com Windows e Python 3.12. Documentar como atualizar o lock e tratar diferenças de plataforma.
3. Criar um comando de preparação para Windows, documentado e repetível, que crie ou reutilize o ambiente virtual, instale as dependências, prepare o banco e confira os recursos selecionados na configuração.
4. No modo de verificação real, baixar previamente modelo e tokenizador NLI usando o nome e a revisão configurados, em um cache definido de forma consistente entre build e execução. Validar a integridade por carregamento local dos artefatos necessários.
5. Validar o índice FAISS e seus metadados. Se o integral estiver selecionado e ausente, informar o caminho e como disponibilizá-lo; não presumir uma origem de download. Preservar artefatos e dados já existentes.
6. Na execução normal, impedir downloads automáticos de modelos e apresentar instrução para executar novamente a preparação quando faltar um recurso. Diferenciar erro de preparação local de falha de API remota.
7. Atualizar README e `.env.example` com comandos, espaço aproximado necessário, configuração de cache, atualização de modelo e orientação de solução de problemas. Não registrar segredos em logs.

### Aceite e testes

- Uma instalação limpa conclui o build e a aplicação inicia com os recursos locais configurados, sem baixar modelos durante o uso.
- Reexecutar o build preserva banco, sessões e caches válidos; falhas de rede ou artefatos ausentes geram diagnóstico acionável e código de saída não zero.
- Testar com rede bloqueada após a preparação e com diretório de modelo ausente; usar artefatos pequenos e substitutos nos testes automatizados. Distinguir testes locais das verificações manuais que exigem downloads e credenciais reais.
- A reprodução de ambientes, inclusive versão de Python e lock, é documentada; o tamanho e o tempo reais de download são medidos na homologação.

## 2. Exibição e seleção de sessões

### Entregas

1. Definir no contrato do repositório uma operação de listagem de sessões por perfil e modo, retornando identificador e dados suficientes para exibição e ordenação. Preferir uma consulta compatível com o esquema atual; avaliar migração versionada se timestamps ou nomes persistentes forem necessários.
2. Na interface, listar sessões disponíveis e permitir selecioná-las, além de manter a ação de nova conversa. Usar identificador estável, sem depender de um rótulo possivelmente duplicado.
3. Exibir um rótulo útil e a atividade mais recente quando esses dados estiverem disponíveis. Não apresentar texto sensível do histórico como título sem uma decisão explícita sobre privacidade.
4. Ao trocar perfil, modo ou sessão, recuperar o histórico correto e suas inspeções disponíveis; manter isolados os estados visuais e a memória entre perfis.
5. Definir como apresentar sessões anteriores à convenção `streamlit:<modo>:<sessão>`. Preservar os dados e oferecer acesso somente quando a associação de modo puder ser feita de forma inequívoca; documentar eventual limitação.
6. Tratar sessão sem mensagens, falhas de persistência e atualização da lista após um turno confirmado. Não criar histórico falso para uma conversa que ainda não teve turno persistido.

### Aceite e testes

- Conversas persistidas podem ser localizadas e reabertas após reiniciar o Streamlit.
- Perfis, modos e sessões não misturam mensagens ou inspeções; uma conversa nova começa vazia.
- Testar identificadores especiais, ordem, ausência de sessões, turnos incompletos, compatibilidade com banco existente e recuperação após reinício.

## 3. Progresso visível da consulta

### Entregas

1. Definir eventos de progresso independentes da interface, com identidade do turno, etapa, estado e horário. A emissão deve ser opcional para não acoplar o orquestrador ao Streamlit.
2. Instrumentar os pontos reais do fluxo: preparação de contexto, execução do agente e chamadas às fontes, verificação factual/lógica e persistência. Distinguir início, conclusão e falha; não inferir que uma ferramenta foi usada antes de seu evento real.
3. Avaliar o reaproveitamento dos callbacks existentes e estabelecer uma forma compatível com o modelo de execução do Streamlit para atualizar a interface durante uma operação em andamento. Evitar chamadas Streamlit em threads sem contexto; se necessário, usar fila de eventos e consumo no contexto apropriado.
4. Exibir indicador acessível com etapa atual e mensagens simples, sem porcentagem inventada. Em falhas, encerrar o indicador e informar a ação possível, sem mostrar credenciais, payloads ou dados pessoais desnecessários.
5. Garantir que eventos de um turno não apareçam em outro perfil, sessão ou consulta. A reexecução da página não deve duplicar chamadas ou persistir turnos parciais.

### Aceite e testes

- O usuário percebe que a consulta está em andamento antes de receber a resposta e vê mudanças apenas quando etapas reais ocorrem.
- Testar fluxo bem-sucedido, fonte indisponível, erro do modelo/verificador, operação lenta e isolamento entre sessões. Verificar que indicadores sempre terminam em sucesso ou falha.

## 4. Cache em três níveis

### Desenho a validar antes da implementação

No projeto de referência, o nível 1 armazena **decisões Jev**, o nível 2 armazena **preparo e índice**, e o nível 3 armazena **análises e pares verificados**. Adaptar a arquitetura, os contratos e as regras de validade ao fluxo deste projeto; não copiar cegamente as chaves ou afirmar equivalência com uma etapa Jev inexistente.

1. **Nível 1 — decisões intermediárias:** identificar operações determinísticas ou classificações reutilizáveis do fluxo atual. Uma possível candidata é a comparação NLI de uma premissa e uma afirmação, desde que a chave inclua textos ou hashes, origem/versão da evidência, modelo, revisão e política aplicável. Confirmar utilidade e granularidade antes de implementar; nunca reutilizar falhas técnicas como decisões.
2. **Nível 2 — preparo documental e índice:** armazenar ou reconhecer artefatos de preparo e busca por manifesto verificável, com hashes das fontes, versão do segmentador, configuração do vetorizador, dimensão, versão do formato e índice correspondente. Verificar o que já está pré-construído e evitar duplicar o FAISS existente.
3. **Nível 3 — análises verificadas:** modelar resultados documentais estruturados reutilizáveis para medicamentos ou pares, quando houver identidade, escopo, evidências e validação suficientes. Usar chave canônica para pares apenas quando a operação for simétrica, preservando a direção de cada evidência. Respostas livres que dependam de histórico ou de dados do perfil não são compartilháveis por padrão.

### Validade e integração

- Incluir nas chaves ou manifestos modo real/simulado, versões de fonte, modelo, prompt, regras e verificador, além dos parâmetros relevantes. Definir expiração ou revalidação para fontes mutáveis como a openFDA.
- Persistir somente resultados completos e aprovados para o escopo de reutilização; distinguir ausência de dados, erro técnico, indisponibilidade e resultado não conclusivo. Mudanças de fonte ou política invalidam entradas afetadas.
- Manter fatos pessoais, memória e histórico isolados por perfil e sessão. Registrar proveniência e hit/miss sem divulgar dados privados ou segredos.
- Definir transações e controle de concorrência para evitar duas gravações conflitantes e recuperação de entradas parciais. Planejar migração SQLite aditiva, índices e política de limpeza/limite de armazenamento sem apagar dados existentes.
- Integrar ao roteamento: verificar a análise válida, depois o preparo válido e, quando necessário, refazer o processamento. Um hit não deve contornar verificações de validade ou misturar simulação e execução real.

### Aceite e testes

- Demonstrar hit e miss em cada nível aplicável, redução efetiva de trabalho e equivalência do resultado validado com e sem cache.
- Testar alteração de documento, modelo, versão, configuração e modo; expiração de dados externos; inversão de pares e direção; erros, concorrência e interrupção durante gravação.
- Comprovar isolamento entre perfis e ausência de reutilização compartilhada de dados pessoais. Medir latência, chamadas evitadas e taxa de acerto em cenários reproduzíveis.

## Sequência proposta

1. Publicar a versão de entrega e a branch de desenvolvimento quando o repositório remoto estiver definido.
2. Inventariar recursos e definir build reproduzível; implementar preparação e testes de execução sem download de modelos.
3. Definir eventos e instrumentar o fluxo; implementar apresentação de progresso e testar falhas.
4. Implementar listagem e seleção de sessões, com compatibilidade de dados existentes.
5. Mapear operações cacheáveis e suas chaves; aprovar desenho de validade e implementar cada nível com testes antes de conectá-lo ao roteamento.
6. Executar testes de regressão, documentar operação e realizar homologação dos modos simulado e real com recursos e credenciais apropriados.

As etapas 3 e 4 podem ser desenvolvidas em paralelo após a preparação da base; a instrumentação pode também registrar métricas necessárias à avaliação dos caches.

## Decisões pendentes

- URL do repositório remoto e nome da branch de desenvolvimento.
- Fonte e distribuição autorizada do índice FAISS integral; até que exista uma fonte, o build somente valida um índice já fornecido.
- Qual operação atual oferece um equivalente útil para o cache de nível 1 e qual análise estruturada pode ser compartilhada no nível 3.
- Política de validade para fontes externas, limite de armazenamento e apresentação de sessões legadas sem modo identificável.
- Formato definitivo do lock e plataformas adicionais a suportar além do Windows/Python 3.12.
