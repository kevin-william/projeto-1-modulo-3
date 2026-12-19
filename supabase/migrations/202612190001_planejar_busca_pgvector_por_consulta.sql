create or replace function public.buscar_trechos_de_bulas(
    p_acervo text, p_embedding extensions.vector, p_nomes text[],
    p_termo text, p_minimo real, p_limite integer
)
returns table (
    span_id text, medicamento_normalizado text, nome_arquivo text, id_bula text,
    texto text, pontuacao double precision
)
language plpgsql stable
set search_path = ''
set plan_cache_mode = 'force_custom_plan'
as $$
begin
    -- Planeja os filtros opcionais com os valores reais para aproveitar o índice por produto.
    return query
    select t.identificador, t.medicamento_normalizado, t.nome_arquivo, t.id_bula, t.texto,
           -(t.embedding operator(extensions.<#>) p_embedding)
    from public.trechos_de_bulas as t
    join public.acervos_de_bulas as a on a.versao = t.acervo
    where a.versao = p_acervo
      and (p_nomes is null or t.medicamento_normalizado = any(p_nomes))
      and (p_termo is null or t.texto_normalizado ~ p_termo)
      and (t.embedding operator(extensions.<#>) p_embedding) <= -p_minimo
    order by t.embedding operator(extensions.<#>) p_embedding, t.identificador
    limit greatest(1, least(p_limite, 100));
end;
$$;
