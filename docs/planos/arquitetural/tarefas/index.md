# Índice de Tarefas Atômicas — Agente Cognitivo de Bulas Médicas e Interações Medicamentosas

- **Plano de origem:** [plano_arquitetural.md](../plano_arquitetural.md)
- **Diretriz de estilo:** [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md)
- **Regra de atomicidade.** Cada tarefa de implementação reúne código, testes e documentação versionável no mesmo commit. A T12 reúne o README de entrega em um commit e registra a execução da regressão, o PDF e o roteiro como evidências locais.
- **Versionamento.** O planejamento permanece em `docs/`, com validação local via `python docs/validar_plano.py`. Os artefatos da T12 saem em `saida/entrega/`. O `README.md` e os cadernos integram o repositório.

---

## Tabela Ordenada de Tarefas

| ID | Título | Fase / Competência | Dependências | Commit único (Conventional Commits) | Status | Progresso |
|---|---|---|---|---|---|---|
| [T01](T01-fundacao-configuracao-contratos-sqlite.md) | Fundação de configuração, contratos de domínio e inicialização do SQLite | Fase 0 | Nenhuma | `chore(fundacao): configurar ambiente, contratos e banco sqlite` | Concluída | 100% |
| [T02](T02-adaptadores-opencode-go-simulado-vetorizador.md) | Adaptadores OpenCode Go, modelo simulado e vetorizador compatível | Fase 0 | `T01` | `feat(adaptadores): implementar adaptador opencode go, modo simulado e vetorizador` | Concluída | 100% |
| [T03](T03-cadeia-executavel-mvp-imperativa-declarativa.md) | Cadeia executável MVP (templates, JSON, Runnable, `@chain` e LCEL) | Fase 1 / Comp. 1 | `T01`, `T02` | `feat(cadeias): implementar cadeia mvp imperativa e declarativa com saida json` | Concluída | 100% |
| [T04](T04-cadeias-compostas-roteador-ptcf-callbacks.md) | Cadeias compostas, roteamento dinâmico, prompt PTCF e callbacks | Fase 2 / Comp. 2 | `T03` | `feat(cadeias): adicionar composicao paralela, roteador dinamico, ptcf e callbacks` | Concluída | 100% |
| [T05](T05-ferramentas-fixas-semanticas-apis.md) | Ferramentas fixas, semânticas, API externa openFDA Drug Label e serviço interno | Fases 2 e 4 / Comp. 2 e 4 | `T02`, `T04` | `feat(ferramentas): integrar ferramentas fixas, semanticas, api externa e servico interno` | Concluída | 100% |
| [T06](T06-consulta-sql-segura-faiss-reescrita.md) | Text-to-Query SQLite seguro, FAISS existente e transformação de consulta | Fase 4 / Comp. 4 | `T01`, `T02`, `T05` | `feat(ferramentas): implementar text-to-sql seguro, busca faiss e reescrita de consulta` | Concluída | 100% |
| [T07](T07-agente-react-ferramentas-confiabilidade.md) | Agente ReAct com ferramentas reais, confiabilidade e caderno da Competência 2 | Fase 2 / Comp. 2 | `T04`, `T05`, `T06` | `feat(agente): construir agente react com ferramentas, memoria e confiabilidade` | Concluída | 100% |
| [T08](T08-memoria-coala-intencao-chatbot-multiturno.md) | Memória CoALA, reconhecimento de intenção e chatbot multi-turno | Fase 3 / Comp. 3 | `T01`, `T02`, `T07` | `feat(memoria): implementar memoria coala, reconhecimento de intencao e chatbot multi-turno` | Concluída | 100% |
| [T09](T09-verificacao-factual-coerencia-agente-integrador.md) | Verificação factual (NLI), coerência lógica e agente integrador único | Fase 5 / Comp. 5 | `T05`, `T06`, `T08` | `feat(verificacao): integrar verificacao factual nli e coerencia logica ao agente unico` | Concluída | 100% |
| [T10](T10-interface-streamlit-memoria-inspecao.md) | Interface Streamlit conectada ao agente integrador e à memória | Fase 5 / Comp. 5 | `T09` | `feat(interface): construir aplicacao streamlit com memoria e inspecao de ferramentas` | Concluída | 100% |
| [T11](T11-avaliacao-langsmith-qualidade-trajetoria.md) | Avaliação sistemática de qualidade e trajetória no LangSmith | Fase 5 / Comp. 5 | `T09` | `feat(avaliacao): implementar avaliacao de qualidade e trajetoria no langsmith` | Concluída | 100% |
| [T12](T12-validacao-final-relatorio-pdf-roteiro-video.md) | Validação final, README de entrega, relatório ABNT (PDF) e roteiro de vídeo | Fase 6 | `T10`, `T11` | `docs(entrega): atualizar readme e finalizar artefatos de entrega` | Concluída | 100% |

A tabela acompanha a implementação. O experimento remoto da T11 está publicado no LangSmith. O aceite acadêmico da T12 aguarda o vídeo de demonstração com link acessível.

---

## Ordem de execução

```text
T01 -> T02 -> T03 -> T04 -> T05 -> T06 -> T07 -> T08 -> T09
T10 e T11 dependem da T09 e podem ser executadas em qualquer ordem.
T12 depende da T10 e da T11.
```

A tabela registra as dependências diretas, inclusive reuso de contratos e módulos.

A T02 inicia o [desacoplamento e a testabilidade](../plano_arquitetural.md#desacoplamento-e-testabilidade-a-partir-da-t02). A montagem explícita começa na T07, com memória na T08 e verificação na T09.

## Pré-requisitos por modo

| Modo ou evidência | Pré-requisito | Resultado esperado |
|---|---|---|
| Validação documental | Python 3, sem dependências adicionais | Executar `python docs/validar_plano.py` na cópia de planejamento |
| `pytest` e cadernos simulados | Ambiente Python 3.12. A instalação pode precisar de rede | Execução sem credenciais ou serviços externos, com amostra FAISS e dados sintéticos. O HTTP interno usa loopback |
| Diagnóstico FAISS (`pytest -m faiss_integral`) | Par íntegro de índice e metadados do acervo integral | Comparação antes/depois no notebook `04`. A amostra cobre a reprodução portátil |
| OpenCode Go (`pytest -m opencode_go`) | Rede e `OPENCODE_GO_API_KEY` com assinatura ativa | Chamada autenticada do modelo e ida e volta real de ferramenta quando esse modo for usado na demonstração |
| openFDA (`pytest -m openfda`) | Rede e disponibilidade do endpoint Drug Label | Chamada real registrada na demonstração acadêmica |
| LangSmith hospedado (`pytest -m langsmith`) | Rede e `LANGSMITH_API_KEY`. OpenCode Go exige chave própria se usado | Experimento remoto de qualidade e trajetória obrigatório na entrega acadêmica |
| NLI da entrega (`pytest -m nli_real`) | Modelo NLI real, dependências e revisão dos pesos registrados | Demonstração em português e evidência do modelo em execução. A suíte simulada usa um substituto determinístico |
| Entrega acadêmica | Nome no PDF, experimento LangSmith, NLI real e gravação pelo aluno | PDF revisado, evidências, vídeo com tela e webcam e link de entrega |

---

## Decisões aprovadas

- A entrega acadêmica exige modelo NLI em execução e experimento real no LangSmith. O mDeBERTa permanece como candidato e sua adoção depende do teste em português na T09.
- Usar os equivalentes modernos da Aula 08 e documentar no caderno correspondente a relação com os construtos citados na rubrica.
- Integrar apenas openFDA Drug Label como API pública. O serviço interno da T05 faz parte da arquitetura.
- A T06 depende da T05. A T07 implementa a poda de contexto, e a T08 acrescenta sumarização e memória durável em SQLite.
- Selecionar explicitamente a amostra FAISS. Retornar resposta de limitação quando faltar evidência. Gerar os artefatos locais em `saida/entrega/`.

- Usar `typing.Protocol` e injeção explícita, com contratos neutros em `fonte/configuracao/protocolos_de_dominio.py`, dublês tipados em `testes/dubles/` e `httpx.MockTransport` na borda HTTP.
- Introduzir contratos, dublês iniciais e marcadores na T02. Manter o `pytest` padrão offline e rodar cada integração real por marcador. Introduzir a montagem explícita na T07 e ampliá-la na T08 e T09.

## Progresso Agregado

- **Total de tarefas:** 12
- **Concluídas:** 12 / 12 (100%)
- **Em andamento:** 0
- **Não iniciadas:** 0
