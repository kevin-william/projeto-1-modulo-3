"""Gera o diagrama SVG e PNG da arquitetura de engenharia com enfase no grafo LangGraph.

Saidas:
- docs/diagrama_engenharia_grafo.svg
- docs/diagrama_engenharia_grafo.png
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape


WIDTH = 2000
HEIGHT = 1380

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_SVG = RAIZ / "docs" / "diagrama_engenharia_grafo.svg"
CAMINHO_PNG = RAIZ / "docs" / "diagrama_engenharia_grafo.png"


class ConstrutorSvg:
    """Construtor minimalista e deterministico de diagramas SVG de arquitetura."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.elementos: list[str] = []

    def add(self, trecho: str) -> None:
        self.elementos.append(trecho)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        rx: float = 12,
        fill: str = "#FFFFFF",
        stroke: str = "#CBD5E1",
        stroke_width: float = 1.8,
        dasharray: str | None = None,
        fill_opacity: float | None = None,
        shadow: bool = False,
    ) -> None:
        attrs = [
            f'x="{x}"',
            f'y="{y}"',
            f'width="{w}"',
            f'height="{h}"',
            f'rx="{rx}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width}"',
        ]
        if dasharray:
            attrs.append(f'stroke-dasharray="{dasharray}"')
        if fill_opacity is not None:
            attrs.append(f'fill-opacity="{fill_opacity}"')
        if shadow:
            attrs.append('filter="url(#card-shadow)"')
        self.add(f'  <rect {" ".join(attrs)} />')

    def text(
        self,
        x: float,
        y: float,
        conteudo: str,
        *,
        cls: str = "font box-sub",
        fill: str | None = None,
        anchor: str = "start",
    ) -> None:
        attrs = [f'x="{x}"', f'y="{y}"', f'class="{cls}"', f'text-anchor="{anchor}"']
        if fill:
            attrs.append(f'fill="{fill}"')
        self.add(f'  <text {" ".join(attrs)}>{escape(conteudo)}</text>')

    def pill(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        *,
        fill: str,
        stroke: str,
        text_fill: str = "#FFFFFF",
        cls: str = "font pill-text",
    ) -> None:
        self.rect(x, y, w, h, rx=h / 2, fill=fill, stroke=stroke, stroke_width=2)
        self.text(x + w / 2, y + h / 2 + 4.5, label, cls=cls, fill=text_fill, anchor="middle")

    def code_chip(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        texto: str,
        *,
        fill: str = "#F1F5F9",
        text_fill: str = "#334155",
    ) -> None:
        self.rect(x, y, w, h, rx=5, fill=fill, stroke="none", stroke_width=0)
        self.text(x + 8, y + h / 2 + 3.6, texto, cls="code-text", fill=text_fill)

    def node_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        badge: str,
        title: str,
        lines: list[str],
        accent: str,
        bg: str = "#FFFFFF",
        code_pill: str | None = None,
        badge_bg: str | None = None,
    ) -> None:
        self.rect(x, y, w, h, rx=12, fill=bg, stroke=accent, stroke_width=2.1, shadow=True)
        if badge_bg:
            badge_w = min(w - 24, max(84, len(badge) * 6.4 + 18))
            self.rect(x + 12, y + 9, badge_w, 19, rx=5, fill=badge_bg, stroke="none", stroke_width=0)
            self.text(x + 19, y + 22, badge, cls="font badge", fill=accent)
            title_y = y + 45
        else:
            self.text(x + 14, y + 21, badge, cls="font badge", fill=accent)
            title_y = y + 41

        self.text(x + 14, title_y, title, cls="font box-title")
        curr_y = title_y + 18
        for linha in lines:
            self.text(x + 14, curr_y, linha, cls="font box-sub")
            curr_y += 16

        if code_pill:
            chip_y = y + h - 29
            last_text_bottom = (curr_y - 16) + 3 if lines else title_y + 3
            if last_text_bottom > chip_y - 4:
                raise ValueError(
                    f"Sobreposicao de texto no card '{title}': "
                    f"last_text_bottom={last_text_bottom} > chip_y-4={chip_y - 4} (h={h})"
                )
            self.code_chip(x + 12, chip_y, w - 24, 21, code_pill)

    def section_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        title: str,
        accent: str,
        bg: str,
        border: str,
        dashed: bool = True,
        title_w: float | None = None,
    ) -> None:
        self.rect(
            x,
            y,
            w,
            h,
            rx=16,
            fill=bg,
            stroke=border,
            stroke_width=2,
            dasharray="8 6" if dashed else None,
            fill_opacity=0.65,
        )
        tw = title_w if title_w is not None else max(220, len(title) * 7.6 + 28)
        self.rect(x + 18, y - 14, tw, 28, rx=8, fill=accent, stroke="none", stroke_width=0)
        self.text(x + 30, y + 5, title, cls="font section-title", fill="#FFFFFF")

    def path(
        self,
        d: str,
        *,
        stroke: str = "#475569",
        stroke_width: float = 2.2,
        marker_end: str | None = "arr-slate",
        marker_start: str | None = None,
        dasharray: str | None = None,
    ) -> None:
        attrs = [
            f'd="{d}"',
            'fill="none"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width}"',
            'stroke-linecap="round"',
            'stroke-linejoin="round"',
        ]
        if dasharray:
            attrs.append(f'stroke-dasharray="{dasharray}"')
        if marker_end:
            attrs.append(f'marker-end="url(#{marker_end})"')
        if marker_start:
            attrs.append(f'marker-start="url(#{marker_start})"')
        self.add(f'  <path {" ".join(attrs)} />')

    def edge_label(
        self,
        x: float,
        y: float,
        texto: str,
        *,
        bg: str = "#FFFFFF",
        stroke: str = "#CBD5E1",
        text_fill: str = "#334155",
    ) -> None:
        w = max(56, len(texto) * 6.4 + 18)
        h = 20
        self.rect(x - w / 2, y - h / 2, w, h, rx=6, fill=bg, stroke=stroke, stroke_width=1.1)
        self.text(x, y + 3.8, texto, cls="font arrow-label", fill=text_fill, anchor="middle")

    def render(self) -> str:
        defs = """  <defs>
    <style>
      .font { font-family: "Segoe UI", Arial, Helvetica, sans-serif; }
      .title { font-size: 30px; font-weight: 700; fill: #0F172A; }
      .subtitle { font-size: 14.5px; fill: #475569; }
      .section-title { font-size: 12.5px; font-weight: 700; letter-spacing: 0.45px; }
      .box-title { font-size: 14.5px; font-weight: 700; fill: #0F172A; }
      .box-sub { font-size: 11.6px; fill: #475569; }
      .code-text { font-size: 10.4px; font-family: "Consolas", "Courier New", monospace; }
      .badge { font-size: 10.2px; font-weight: 700; letter-spacing: 0.35px; }
      .pill-text { font-size: 12px; font-weight: 700; }
      .arrow-label { font-size: 10.4px; font-weight: 600; }
      .legend-text { font-size: 11.5px; font-weight: 600; fill: #334155; }
    </style>
    <filter id="card-shadow" x="-6%" y="-6%" width="114%" height="118%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.07" />
    </filter>
    <marker id="arr-slate" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563EB" />
    </marker>
    <marker id="arr-violet" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#7C3AED" />
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0D9488" />
    </marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#D97706" />
    </marker>
    <marker id="arr-emerald" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" />
    </marker>
    <marker id="arr-rose" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#E11D48" />
    </marker>
  </defs>"""
        corpo = "\n".join(self.elementos)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">\n'
            f"{defs}\n"
            f'  <rect width="{self.width}" height="{self.height}" fill="#F8FAFC" />\n'
            f"{corpo}\n"
            f"</svg>\n"
        )


def construir_diagrama() -> str:
    svg = ConstrutorSvg(WIDTH, HEIGHT)

    # =========================================================================
    # 1. CABECALHO & LEGENDA
    # =========================================================================
    svg.text(
        40,
        48,
        "Estrutura de Engenharia do Projeto — Ênfase no Grafo Multiagente (LangGraph)",
        cls="font title",
    )
    svg.text(
        40,
        76,
        "Agente Cognitivo de Bulas Médicas e Interações • LangChain 1.6.0 + LangGraph 1.3.3 • Execução real local (sem modo simulado em produção)",
        cls="font subtitle",
    )

    # Caixa de legenda no topo direito (mais larga para folga confortável)
    svg.rect(1250, 20, 710, 68, rx=12, fill="#FFFFFF", stroke="#CBD5E1", stroke_width=1.5, shadow=True)
    svg.text(1268, 42, "LEGENDA DO GRAFO & CAMADAS", cls="font badge", fill="#475569")

    itens_legenda = [
        (1268, 66, "#2563EB", "Supervisor / Roteamento"),
        (1446, 66, "#7C3AED", "Subgrafos A2A / Pesquisadores"),
        (1656, 66, "#0D9488", "Subgrafo ReAct / Fontes"),
        (1836, 66, "#D97706", "HITL / Decisão"),
    ]
    for lx, ly, cor, texto in itens_legenda:
        svg.rect(lx, ly - 10, 12, 12, rx=3, fill=cor, stroke="none", stroke_width=0)
        svg.text(lx + 18, ly, texto, cls="font legend-text")

    # =========================================================================
    # 2. COLUNA ESQUERDA — ENTRADA, ORQUESTRACAO & MEMORIA (x=40..360)
    # =========================================================================
    svg.section_box(
        40,
        122,
        320,
        1060,
        title="ENTRADA, ORQUESTRAÇÃO & MEMÓRIA",
        accent="#334155",
        bg="#F1F5F9",
        border="#94A3B8",
        title_w=286,
    )

    svg.node_card(
        58,
        154,
        284,
        146,
        badge="1. INTERFACES LOCAIS",
        title="Streamlit & Agent Server",
        lines=[
            "• UI conversacional + st.status ao vivo",
            "• Revisão humana (aprovar/rejeitar/editar)",
            "• Loopback opcional (langgraph dev :2024)",
        ],
        accent="#2563EB",
        badge_bg="#EFF6FF",
        code_pill="aplicacao_streamlit.py | langgraph.json",
    )

    svg.node_card(
        58,
        332,
        284,
        204,
        badge="2. ORQUESTRAÇÃO DE TURNO",
        title="OrquestradorDeConversa",
        lines=[
            "• AdmissaoDeTurnos (FileLock por thread)",
            "• ReconhecedorDeIntencao + pares do perfil",
            "• Atalho cadastral direto (sem LLM)",
            "• Despacho via stream(..., subgraphs=True)",
            "• Bloqueia 2ª consulta durante HITL",
        ],
        accent="#1D4ED8",
        badge_bg="#DBEAFE",
        code_pill="fonte/agente/orquestrador_de_conversa.py",
    )

    svg.node_card(
        58,
        568,
        284,
        290,
        badge="3. MEMÓRIA & CHECKPOINTS",
        title="Curto Prazo, CoALA & SQLite",
        lines=[
            "• Curto prazo: GerenciadorDeJanelaComPoda",
            "  (trim_messages 2/3 + resumo incremental)",
            "• Longo prazo CoALA isolada por perfil:",
            "  fatos declarados + memória episódica*",
            "• Checkpoints: SqliteSaver + JsonPlus",
            "  (.checkpoints.sqlite3 por thread SHA-256)",
            "• Perfis & Sessões: BEGIN IMMEDIATE",
            "  (*promoção episódica só se aprovado=True)",
        ],
        accent="#0F766E",
        badge_bg="#CCFBF1",
        code_pill="fonte/memoria/ + dados/*.sqlite3",
    )

    svg.node_card(
        58,
        890,
        284,
        270,
        badge="4. CONTRATOS & CONFIGURAÇÃO",
        title="Tipagem & Fail-Fast (.env)",
        lines=[
            "• ConfiguracaoDoSistema (Pydantic)",
            "• Contratos tipados: TarefaDocumental,",
            "  ArtefatoDePesquisa, ParecerDocumental,",
            "  RespostaDaConsulta, RevisaoPendente",
            "• Protocolos neutros (desacoplamento)",
            "• Bloqueio explícito de modo simulado",
            "• Propagação segura LANGSMITH_WORKSPACE_ID",
        ],
        accent="#475569",
        badge_bg="#E2E8F0",
        code_pill="fonte/configuracao/",
    )

    # Setas internas da coluna esquerda
    svg.path("M 200 300 L 200 330", stroke="#2563EB", marker_end="arr-blue")
    svg.path("M 200 536 L 200 566", stroke="#0F766E", marker_end="arr-teal", marker_start="arr-teal")

    # =========================================================================
    # 3. ZONA CENTRAL HERO — NUCLEO DO GRAFO LANGGRAPH (x=395..1565)
    # =========================================================================
    svg.section_box(
        395,
        122,
        1170,
        1060,
        title="NÚCLEO DO GRAFO — StateGraph[EstadoDaCoordenacao] (supervisor_documental)",
        accent="#1D4ED8",
        bg="#EFF6FF",
        border="#60A5FA",
        title_w=585,
    )

    # --- ROW 1: START -> rotear -> destino() (y=152..268) ---
    svg.pill(418, 190, 76, 38, "START", fill="#0F172A", stroke="#0F172A")

    svg.node_card(
        530,
        152,
        280,
        116,
        badge="NÓ 1 • AGENT ROUTER",
        title="rotear",
        lines=[
            "Seleção determinística de capacidade",
            "baseada na consulta e pares do perfil",
        ],
        accent="#2563EB",
        badge_bg="#EFF6FF",
        code_pill="rotear_consulta() -> DecisaoDeRoteamento",
    )

    # No condicional destino()
    svg.rect(848, 174, 240, 72, rx=36, fill="#FFFFFF", stroke="#2563EB", stroke_width=2.2, shadow=True)
    svg.text(968, 199, "ARESTA CONDICIONAL", cls="font badge", fill="#2563EB", anchor="middle")
    svg.text(968, 219, "destino(estado)", cls="font box-title", anchor="middle")
    svg.text(968, 235, "4 rotas tipadas (DestinoDocumental)", cls="font box-sub", anchor="middle")

    # Seta Orquestrador -> START
    svg.path("M 342 405 L 376 405 L 376 209 L 416 209", stroke="#2563EB", stroke_width=2.4, marker_end="arr-blue")
    # Setas START -> rotear -> destino
    svg.path("M 494 209 L 528 209", stroke="#2563EB", stroke_width=2.4, marker_end="arr-blue")
    svg.path("M 810 209 L 846 209", stroke="#2563EB", stroke_width=2.4, marker_end="arr-blue")

    # --- ROW 2: SUBGRAFOS PESQUISADORES (A2A 1.0 / AgentTool) (y=302..460) ---
    svg.section_box(
        420,
        302,
        980,
        158,
        title="SUBGRAFOS PESQUISADORES • DELEGAÇÃO A2A 1.0 (AgentCard + JSON-RPC ASGI) / AgentTool",
        accent="#7C3AED",
        bg="#F5F3FF",
        border="#A78BFA",
        title_w=645,
    )

    svg.node_card(
        438,
        344,
        302,
        102,
        badge="ESPECIALISTA 1 • BULAS",
        title="pesquisador",
        lines=["Capacidade: pesquisa-documental-de-bulas"],
        accent="#7C3AED",
        badge_bg="#EDE9FE",
        code_pill="consultar_fontes -> FAISS / PGVector",
    )

    svg.node_card(
        759,
        344,
        302,
        102,
        badge="ESPECIALISTA 2 • CATÁLOGO",
        title="pesquisador_catalogo",
        lines=["Capacidade: consulta-catalogo-sqlite"],
        accent="#7C3AED",
        badge_bg="#EDE9FE",
        code_pill="consultar_fontes -> SQLite read-only",
    )

    svg.node_card(
        1080,
        344,
        302,
        102,
        badge="ESPECIALISTA 3 • REGULATÓRIO",
        title="pesquisador_regulatorio",
        lines=["Capacidade: consulta-regulatoria-openfda"],
        accent="#7C3AED",
        badge_bg="#EDE9FE",
        code_pill="consultar_fontes -> openFDA API",
    )

    # Seta destino() entra à direita do titulo roxo (x=1145) e distribui internamente (y=328)
    svg.path("M 968 246 L 968 272 L 1145 272 L 1145 328", stroke="#7C3AED", stroke_width=2.1, marker_end=None)
    svg.path("M 1145 328 L 589 328 L 589 342", stroke="#7C3AED", stroke_width=2.0, marker_end="arr-violet")
    svg.path("M 1145 328 L 910 328 L 910 342", stroke="#7C3AED", stroke_width=2.0, marker_end="arr-violet")
    svg.path("M 1145 328 L 1231 328 L 1231 342", stroke="#7C3AED", stroke_width=2.0, marker_end="arr-violet")

    # Atalho pares == [] (verificar-escopo) pela faixa direita livre (x=1518) -> verificador
    svg.path(
        "M 1088 209 L 1518 209 L 1518 686 L 830 686 L 830 706",
        stroke="#E11D48",
        stroke_width=2.1,
        dasharray="6 4",
        marker_end="arr-rose",
    )
    svg.edge_label(
        1310,
        209,
        "pares == [] (verificar-escopo: atalho direto)",
        bg="#FFF1F2",
        stroke="#FDA4AF",
        text_fill="#BE123C",
    )

    # --- ROW 3: SUBGRAFO REACT INTERNO (construtor_do_agente.py) (y=492..666) ---
    svg.section_box(
        420,
        492,
        980,
        174,
        title="SUBGRAFO REACT INTERNO — StateGraph[EstadoReAct] (executado pelos pesquisadores)",
        accent="#0D9488",
        bg="#F0FDFA",
        border="#5EEAD4",
        title_w=605,
    )

    # Conector pesquisadores -> ReAct (entra à direita da barra de titulo teal, em x=1145)
    svg.path("M 1145 460 L 1145 490", stroke="#7C3AED", stroke_width=2.0, dasharray="4 3", marker_end="arr-violet")

    svg.pill(436, 560, 62, 32, "START", fill="#0F766E", stroke="#0F766E")

    svg.node_card(
        518,
        524,
        148,
        104,
        badge="NÓ INICIAL",
        title="iniciar_turno",
        lines=["chamadas = 0"],
        accent="#0D9488",
        badge_bg="#CCFBF1",
        code_pill="EstadoReAct",
    )

    svg.node_card(
        696,
        518,
        246,
        116,
        badge="NÓ LLM • MIDDLEWARE",
        title="modelo",
        lines=["Wrap: poda de janela + escopo", "Limite: 6 chamadas / 12 passos"],
        accent="#0D9488",
        badge_bg="#CCFBF1",
        code_pill="chamar_modelo() | PTCF",
    )

    svg.node_card(
        1026,
        518,
        254,
        116,
        badge="NÓ FERRAMENTAS + GUARDRAIL",
        title="tools (ToolNode)",
        lines=["Wrap: limitar_consultas_documentais", "Anti-injeção: isolar_instrucoes_da_fonte"],
        accent="#0D9488",
        badge_bg="#CCFBF1",
        code_pill="handle_tool_errors + quarentena",
    )

    svg.pill(1320, 560, 62, 32, "END", fill="#0F766E", stroke="#0F766E")

    # Setas internas do ReAct
    svg.path("M 498 576 L 516 576", stroke="#0D9488", marker_end="arr-teal")
    svg.path("M 666 576 L 694 576", stroke="#0D9488", marker_end="arr-teal")
    # Ciclo modelo <-> tools
    svg.path("M 942 558 L 1024 558", stroke="#0D9488", stroke_width=2.2, marker_end="arr-teal")
    svg.edge_label(983, 544, "tool_calls", bg="#F0FDFA", stroke="#5EEAD4", text_fill="#0F766E")
    svg.path("M 1026 594 L 944 594", stroke="#0D9488", stroke_width=2.2, marker_end="arr-teal")
    svg.edge_label(983, 608, "ToolMessage", bg="#F0FDFA", stroke="#5EEAD4", text_fill="#0F766E")
    # Saida modelo -> END por baixo de tools
    svg.path("M 819 634 L 819 652 L 1351 652 L 1351 594", stroke="#0D9488", stroke_width=1.9, marker_end="arr-teal")
    svg.edge_label(1135, 652, "tools_condition -> END (minuta pronta)", bg="#F0FDFA", stroke="#5EEAD4", text_fill="#0F766E")

    # --- ROW 4: compor_resposta -> verificador -> auditor -> consenso (y=708..842) ---
    svg.path("M 530 666 L 530 706", stroke="#2563EB", stroke_width=2.3, marker_end="arr-blue")

    svg.node_card(
        420,
        708,
        220,
        134,
        badge="NÓ 2 • CONVERGÊNCIA",
        title="compor_resposta",
        lines=[
            "Consolida minuta e referências",
            "do ArtefatoDePesquisa",
            "(emite evento COMPOSICAO)",
        ],
        accent="#2563EB",
        badge_bg="#EFF6FF",
        code_pill="PropostaDeResposta",
    )

    svg.node_card(
        678,
        708,
        304,
        134,
        badge="SUBGRAFO • VERIFICAÇÃO (PESO 0.65)",
        title="verificador (avaliar_proposta)",
        lines=[
            "• NLI mDeBERTa-v3-base-mnli-xnli (0.75)",
            "• Cache N1 (168h) + ValidadorDeCoerencia",
            "• Conflito entre origens -> requer_revisao",
        ],
        accent="#059669",
        badge_bg="#ECFDF5",
        code_pill="AgentTool -> ParecerDocumental",
    )

    svg.node_card(
        1018,
        708,
        244,
        134,
        badge="NÓ 3 • FIDELIDADE (PESO 0.35)",
        title="auditor",
        lines=[
            "• Confere escopo exclusivo de fonte",
            "• Exige referências não vazias",
            "• Bloqueia eco de prompt injection",
        ],
        accent="#059669",
        badge_bg="#ECFDF5",
        code_pill="auditar_fidelidade() -> VotoDeAgente",
    )

    svg.node_card(
        1296,
        708,
        248,
        134,
        badge="NÓ 4 • DECISÃO PONDERADA",
        title="consenso",
        lines=[
            "Fórmula: 0.65·Verif + 0.35·Audit",
            "Limiar de aprovação: >= 0.80",
            "Divergência -> força requer_revisao",
        ],
        accent="#D97706",
        badge_bg="#FFFBEB",
        code_pill="formar_consenso() -> Consenso",
    )

    # Setas da Row 4
    svg.path("M 640 775 L 676 775", stroke="#2563EB", stroke_width=2.3, marker_end="arr-blue")
    svg.path("M 982 775 L 1016 775", stroke="#059669", stroke_width=2.3, marker_end="arr-emerald")
    svg.path("M 1262 775 L 1294 775", stroke="#D97706", stroke_width=2.3, marker_end="arr-amber")

    # --- ROW 5: definir_publicacao -> revisar (HITL) / publicar_resposta -> END (y=874..1156) ---
    svg.rect(1296, 876, 248, 56, rx=28, fill="#FFFFFF", stroke="#D97706", stroke_width=2.2, shadow=True)
    svg.text(1420, 899, "ARESTA CONDICIONAL", cls="font badge", fill="#D97706", anchor="middle")
    svg.text(1420, 918, "definir_publicacao()", cls="font box-title", anchor="middle")

    # Seta consenso -> definir_publicacao
    svg.path("M 1420 842 L 1420 874", stroke="#D97706", stroke_width=2.3, marker_end="arr-amber")

    # No revisar (HITL)
    svg.node_card(
        420,
        968,
        526,
        190,
        badge="NÓ 5 • CHECKPOINT HUMANO (HITL — interrupt / resume)",
        title="revisar",
        lines=[
            "• Pausa a execução com interrupt({...}) e persiste estado no SqliteSaver",
            "• Retorna RevisaoPendente (proposta, motivo, referências) à UI / Agent Server",
            "• Retoma na mesma thread via Command(resume=DecisaoDeRevisao):",
            "    1) aprovar -> mantém parecer    2) rejeitar -> publica limitação humana",
            "    3) editar  -> reexecuta verificar_edicao() contra as evidências originais",
            "• Registra trilha auditável: revisor, justificativa e horario_utc no checkpoint",
        ],
        accent="#D97706",
        bg="#FFFBEB",
        badge_bg="#FEF3C7",
        code_pill="interrupt() -> Command(resume=...) | decisao_humana",
    )

    # No publicar_resposta
    svg.node_card(
        1014,
        984,
        326,
        158,
        badge="NÓ 6 • SAÍDA ESTRUTURADA",
        title="publicar_resposta",
        lines=[
            "• Entrega RespostaDaConsulta tipada:",
            "  texto, referencias, limitacoes,",
            "  verificada e estado_da_revisao",
            "• Persiste turno e (se aprovado) CoALA",
        ],
        accent="#059669",
        badge_bg="#ECFDF5",
        code_pill="RespostaDaConsulta -> UI / API",
    )

    svg.pill(1396, 1040, 146, 46, "END (Turno)", fill="#059669", stroke="#047857")

    # Seta condicional A: definir_publicacao -> revisar (HITL)
    svg.path(
        "M 1296 904 L 683 904 L 683 966",
        stroke="#D97706",
        stroke_width=2.3,
        dasharray="6 4",
        marker_end="arr-amber",
    )
    svg.edge_label(
        985,
        904,
        "checkpointer + (requer_revisao ou solicitar_revisao)",
        bg="#FFFBEB",
        stroke="#FCD34D",
        text_fill="#B45309",
    )

    # Seta condicional B: definir_publicacao -> publicar_resposta (direto)
    svg.path(
        "M 1420 932 L 1420 956 L 1177 956 L 1177 982",
        stroke="#059669",
        stroke_width=2.3,
        marker_end="arr-emerald",
    )
    svg.edge_label(
        1305,
        956,
        "aprovado ou limitação direta",
        bg="#ECFDF5",
        stroke="#6EE7B7",
        text_fill="#047857",
    )

    # Seta revisar -> publicar_resposta -> END
    svg.path("M 946 1063 L 1012 1063", stroke="#D97706", stroke_width=2.3, marker_end="arr-amber")
    svg.path("M 1340 1063 L 1394 1063", stroke="#059669", stroke_width=2.3, marker_end="arr-emerald")

    # Conector checkpoint SqliteSaver (Coluna Esquerda) <-> revisar (HITL)
    svg.path(
        "M 342 760 L 376 760 L 376 1063 L 418 1063",
        stroke="#0F766E",
        stroke_width=1.9,
        dasharray="5 4",
        marker_end="arr-teal",
        marker_start="arr-teal",
    )

    # =========================================================================
    # 4. COLUNA DIREITA — FONTES DE DADOS & PLAN-AND-EXECUTE (x=1600..1960)
    # =========================================================================
    svg.section_box(
        1600,
        122,
        360,
        694,
        title="FONTES, FERRAMENTAS & GUARDRAILS",
        accent="#0D9488",
        bg="#F0FDFA",
        border="#5EEAD4",
        title_w=310,
    )

    svg.node_card(
        1618,
        154,
        324,
        166,
        badge="BUSCA VETORIAL INTEGRAL (25.924 TRECHOS)",
        title="FAISS Local ou Supabase PGVector",
        lines=[
            "• Multi-Query + Reciprocal Rank Fusion (k=60)",
            "• FAISS: IndexFlatIP + Manifesto N2 SHA-256",
            "• PGVector: RPC buscar_trechos_de_bulas +",
            "  validação estrita de procedência integral",
        ],
        accent="#0D9488",
        badge_bg="#CCFBF1",
        code_pill="ferramenta_busca_vetorial | buscador_pgvector",
    )

    svg.node_card(
        1618,
        340,
        324,
        146,
        badge="TEXT-TO-QUERY SOMENTE LEITURA",
        title="Catálogo Estruturado (SQLite)",
        lines=[
            "• ?mode=ro + PRAGMA query_only + LIMIT 20",
            "• set_authorizer restrito a medicamentos e",
            "  interacoes_registradas (timeout 1s)",
        ],
        accent="#0284C7",
        badge_bg="#E0F2FE",
        code_pill="fonte/ferramentas/ferramenta_consulta_sql.py",
    )

    svg.node_card(
        1618,
        506,
        324,
        146,
        badge="APIS EXTERNA & INTERNA",
        title="openFDA & Protocolo HTTP Local",
        lines=[
            "• openFDA Drug Label (tradução PT->EN, 15s)",
            "• 404 -> AUSENCIA | 429/5xx -> INDISPONIVEL",
            "• Serviço interno HTTP loopback + fixas/sem.",
        ],
        accent="#6366F1",
        badge_bg="#EEF2FF",
        code_pill="ferramenta_api_externa | servico_interno",
    )

    svg.node_card(
        1618,
        672,
        324,
        124,
        badge="CONTROLE DE ESCOPO & PROVENIÊNCIA",
        title="Filtro de Evidências + Quarentena",
        lines=[
            "• Valida origem, nome e par exato",
            "• Sem fallback silencioso • regex anti-injeção",
        ],
        accent="#E11D48",
        badge_bg="#FFF1F2",
        code_pill="escopo_de_evidencias | guardrail_documental",
    )

    # Conector ToolNode (Centro) <-> Fontes (Direita) pelo corredor livre (y=476)
    svg.path(
        "M 1185 518 L 1185 476 L 1582 476 L 1582 414 L 1616 414",
        stroke="#0D9488",
        stroke_width=2.1,
        dasharray="5 4",
        marker_end="arr-teal",
        marker_start="arr-teal",
    )

    # --- GRAFO ALTERNATIVO: Plan-and-Execute (y=850..1182) ---
    svg.section_box(
        1600,
        850,
        360,
        332,
        title="GRAFO ALTERNATIVO — Plan-and-Execute",
        accent="#6D28D9",
        bg="#F5F3FF",
        border="#C4B5FD",
        title_w=322,
    )

    svg.text(1618, 886, "Consultas compostas (múltiplos pares):", cls="font box-sub")
    svg.code_chip(1618, 894, 324, 21, "fonte/agente/plan_and_execute.py")

    # Mini-grafo Plan-and-Execute (2x2 layout com setas claras)
    svg.rect(1620, 932, 146, 62, rx=10, fill="#FFFFFF", stroke="#6D28D9", stroke_width=1.8, shadow=True)
    svg.text(1693, 956, "1. planejar", cls="font box-title", anchor="middle")
    svg.text(1693, 976, "até 6 subtarefas", cls="font box-sub", anchor="middle")

    svg.rect(1796, 932, 146, 62, rx=10, fill="#FFFFFF", stroke="#6D28D9", stroke_width=1.8, shadow=True)
    svg.text(1869, 956, "2. executar", cls="font box-title", anchor="middle")
    svg.text(1869, 976, "via subgrafo ReAct", cls="font box-sub", anchor="middle")

    svg.rect(1796, 1030, 146, 62, rx=10, fill="#FFFFFF", stroke="#D97706", stroke_width=1.8, shadow=True)
    svg.text(1869, 1054, "3. replanejar", cls="font box-title", anchor="middle")
    svg.text(1869, 1074, "1 retry se indisponível", cls="font box-sub", anchor="middle")

    svg.rect(1620, 1030, 146, 62, rx=10, fill="#FFFFFF", stroke="#059669", stroke_width=1.8, shadow=True)
    svg.text(1693, 1054, "4. finalizar", cls="font box-title", anchor="middle")
    svg.text(1693, 1074, "agrega respostas -> END", cls="font box-sub", anchor="middle")

    # Setas do mini-grafo Plan-and-Execute
    svg.path("M 1766 963 L 1794 963", stroke="#6D28D9", marker_end="arr-violet")
    svg.path("M 1869 994 L 1869 1028", stroke="#6D28D9", marker_end="arr-violet")
    # Loop replanejar -> executar (pela direita)
    svg.path("M 1942 1061 L 1952 1061 L 1952 963 L 1944 963", stroke="#D97706", stroke_width=1.8, marker_end="arr-amber")
    # Saida replanejar -> finalizar
    svg.path("M 1796 1061 L 1768 1061", stroke="#059669", marker_end="arr-emerald")

    svg.text(
        1780,
        1126,
        "EstadoDoPlano • proxima_acao(): executar | finalizar",
        cls="font box-sub",
        anchor="middle",
    )
    svg.code_chip(1618, 1140, 324, 21, "avaliacao/comparar_arquiteturas_de_raciocinio.py")

    # =========================================================================
    # 5. FAIXA INFERIOR — CAMADAS TRANSVERSAIS DA ENGENHARIA (y=1210..1356)
    # =========================================================================
    transversais = [
        (
            40,
            "ADAPTADORES & MODELOS",
            "LLM Real & Vetorização",
            [
                "• AdaptadorChatOpenCodeGo (Anthropic/OpenAI)",
                "• FabricaDeModelos (modo real único)",
                "• VetorizadorCompativelComBulas (1024d)",
            ],
            "#2563EB",
            "#EFF6FF",
            "fonte/adaptadores/ + fonte/cadeias/",
        ),
        (
            528,
            "CACHE COMPARTILHADO (2 NÍVEIS)",
            "Reutilização Segura & Limite MB",
            [
                "• N1: cache_decisoes_nli (TTL 168h, por perfil)",
                "• N2: manifesto_indice_faiss (validação SHA-256)",
                "• limite_compartilhado (LRU + CACHE_LIMITE_MB)",
            ],
            "#0D9488",
            "#F0FDFA",
            "fonte/cache/ + fonte/preparacao/",
        ),
        (
            1016,
            "OBSERVABILIDADE & TRACING",
            "Eventos, Sanitização & LangSmith",
            [
                "• RegistradorDeExecucaoDoAgente (callbacks)",
                "• EventoDeProgresso + RastreadorDeCache",
                "• LangSmith Tracing (LANGSMITH_TRACING=true)",
            ],
            "#7C3AED",
            "#F5F3FF",
            "fonte/observabilidade/",
        ),
        (
            1504,
            "QUALIDADE, AVALIAÇÃO & OPERAÇÃO",
            "Testes Offline, Rubrica & Scripts",
            [
                "• pytest offline com testes/dubles/ + guardas",
                "• Avaliadores LangSmith (resposta/passo/traj.)",
                "• scripts/preparar_recursos_locais.py + PGVector",
            ],
            "#475569",
            "#F1F5F9",
            "testes/ | avaliacao/ | scripts/",
        ),
    ]

    for x, badge, title, lines, accent, badge_bg, code_pill in transversais:
        svg.node_card(
            x,
            1210,
            456,
            146,
            badge=badge,
            title=title,
            lines=lines,
            accent=accent,
            badge_bg=badge_bg,
            code_pill=code_pill,
        )

    return svg.render()


def encontrar_navegador_headless() -> str | None:
    candidatos = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for caminho in candidatos:
        if Path(caminho).exists():
            return caminho
    for nome in ("msedge", "chrome", "chromium", "google-chrome"):
        achado = shutil.which(nome)
        if achado:
            return achado
    return None


def renderizar_png_via_navegador(caminho_svg: Path, caminho_png: Path, largura: int, altura: int) -> None:
    navegador = encontrar_navegador_headless()
    if not navegador:
        raise RuntimeError(
            "Nenhum navegador Chromium (Edge/Chrome) encontrado para rasterizar o SVG em PNG."
        )

    with tempfile.TemporaryDirectory(prefix="svg2png_") as tmp_dir:
        html_path = Path(tmp_dir) / "render.html"
        svg_uri = caminho_svg.resolve().as_uri()
        html_path.write_text(
            f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; width: {largura}px; height: {altura}px; overflow: hidden; background: #F8FAFC; }}
  img {{ display: block; width: {largura}px; height: {altura}px; }}
</style>
</head>
<body>
  <img src="{svg_uri}" width="{largura}" height="{altura}" />
</body>
</html>""",
            encoding="utf-8",
        )

        cmd = [
            navegador,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={largura},{altura}",
            f"--screenshot={caminho_png.resolve()}",
            html_path.resolve().as_uri(),
        ]
        resultado = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if resultado.returncode != 0 or not caminho_png.exists():
            raise RuntimeError(
                f"Falha ao renderizar PNG com {navegador}: codigo={resultado.returncode}\n{resultado.stderr}"
            )


def main() -> None:
    CAMINHO_SVG.parent.mkdir(parents=True, exist_ok=True)
    conteudo_svg = construir_diagrama()
    CAMINHO_SVG.write_text(conteudo_svg, encoding="utf-8")
    renderizar_png_via_navegador(CAMINHO_SVG, CAMINHO_PNG, WIDTH, HEIGHT)

    print(f"SVG gerado: {CAMINHO_SVG} ({CAMINHO_SVG.stat().st_size:,} bytes)")
    print(f"PNG gerado: {CAMINHO_PNG} ({CAMINHO_PNG.stat().st_size:,} bytes)")

    try:
        from PIL import Image

        with Image.open(CAMINHO_PNG) as img:
            print(f"Dimensoes PNG: {img.size[0]}x{img.size[1]} ({img.mode})")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
