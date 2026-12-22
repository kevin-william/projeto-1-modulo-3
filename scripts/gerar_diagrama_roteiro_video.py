"""Gera a versão para gravação do fluxo documental em SVG e PNG."""

from pathlib import Path
from xml.sax.saxutils import escape

from gerar_diagrama_engenharia_grafo import renderizar_png_via_navegador


LARGURA, ALTURA = 1600, 900
DESTINO = Path(__file__).resolve().parents[1] / "docs" / "diagrama_roteiro_video"
ETAPAS = (
    (
        "Entrada e roteamento",
        "A pergunta chega pelo Streamlit.",
        "O roteador escolhe a fonte ou sinaliza falta de dados.",
    ),
    (
        "Pesquisa",
        "O especialista consulta SQLite, openFDA ou o acervo.",
        "As evidências voltam com as referências.",
    ),
    (
        "Composição",
        "O supervisor no LangGraph monta uma proposta",
        "a partir do material retornado pela pesquisa.",
    ),
    (
        "Verificação e auditoria",
        "O mDeBERTa confere o apoio das fontes.",
        "O auditor checa se a proposta seguiu o pedido.",
    ),
    (
        "Decisão e revisão",
        "O supervisor publica, limita ou aguarda revisão.",
        "Após a decisão humana, o mesmo turno é retomado.",
    ),
)


def construir_svg() -> str:
    partes = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{LARGURA}" height="{ALTURA}" '
        f'viewBox="0 0 {LARGURA} {ALTURA}" role="img" aria-labelledby="titulo descricao">',
        '<title id="titulo">Arquitetura do agente documental em cinco etapas</title>',
        '<desc id="descricao">Da pergunta no Streamlit à decisão de publicação, com pesquisa, composição, verificação e revisão humana.</desc>',
        '<style>',
        'text { font-family: "Segoe UI", Arial, sans-serif; }',
        '.titulo { font-size: 60px; font-weight: 700; fill: #f4f8ff; }',
        '.numero { font-size: 36px; font-weight: 700; fill: #09201e; }',
        '.etapa { font-size: 34px; font-weight: 700; fill: #f4f8ff; }',
        '.fala { font-size: 29px; fill: #d5e2ee; }',
        '</style>',
        '<rect width="1600" height="900" fill="#0c1525"/>',
        '<text class="titulo" x="94" y="105">Arquitetura do agente documental</text>',
    ]
    for numero, (etapa, primeira_linha, segunda_linha) in enumerate(ETAPAS, start=1):
        topo = 144 + (numero - 1) * 145
        centro = topo + 54
        partes.extend(
            [
                f'<g aria-label="{numero}. {escape(etapa)}">',
                f'<rect x="94" y="{topo}" width="1412" height="108" rx="18" '
                'fill="#17263b" stroke="#304762" stroke-width="2"/>',
                f'<circle cx="155" cy="{centro}" r="32" fill="#78e4c7"/>',
                f'<text class="numero" x="155" y="{centro + 12}" '
                f'text-anchor="middle">{numero}</text>',
                f'<text class="etapa" x="210" y="{centro + 12}">{escape(etapa)}</text>',
                f'<path d="M 605 {topo + 22} v 64" stroke="#3b536b" stroke-width="2"/>',
                f'<text class="fala" x="646" y="{topo + 44}">{escape(primeira_linha)}</text>',
                f'<text class="fala" x="646" y="{topo + 82}">{escape(segunda_linha)}</text>',
                '</g>',
            ]
        )
        if numero < len(ETAPAS):
            partes.append(
                f'<path d="M 155 {topo + 114} v 19 m -7 -7 7 7 7 -7" '
                'fill="none" stroke="#78e4c7" stroke-width="3" '
                'stroke-linecap="round" stroke-linejoin="round"/>'
            )
    return "\n".join([*partes, "</svg>", ""])


def main() -> None:
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    svg = DESTINO.with_suffix(".svg")
    png = DESTINO.with_suffix(".png")
    svg.write_text(construir_svg(), encoding="utf-8")
    renderizar_png_via_navegador(svg, png, LARGURA, ALTURA)
    print(f"SVG: {svg}")
    print(f"PNG: {png}")


if __name__ == "__main__":
    main()
