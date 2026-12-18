create schema if not exists extensions;
create extension if not exists vector with schema extensions;

create table if not exists public.acervos_de_bulas (
    versao text primary key,
    quantidade integer not null check (quantidade > 0)
);

create table if not exists public.trechos_de_bulas (
    acervo text not null,
    identificador text not null,
    medicamento_normalizado text not null,
    nome_arquivo text not null,
    id_bula text,
    texto text not null,
    texto_normalizado text not null,
    embedding extensions.vector(1024) not null,
    primary key (acervo, identificador)
);

create index if not exists trechos_de_bulas_por_produto
    on public.trechos_de_bulas (acervo, medicamento_normalizado);
create index if not exists trechos_de_bulas_vetores
    on public.trechos_de_bulas using hnsw (embedding extensions.vector_ip_ops);

alter table public.acervos_de_bulas enable row level security;
alter table public.trechos_de_bulas enable row level security;
revoke all on public.acervos_de_bulas, public.trechos_de_bulas from anon, authenticated;
grant usage on schema extensions to service_role;
grant select, insert, update on public.acervos_de_bulas, public.trechos_de_bulas to service_role;

create or replace function public.publicar_acervo_de_bulas(p_acervo text, p_quantidade integer)
returns void
language plpgsql
set search_path = ''
as $$
begin
    if p_quantidade <= 0 or p_quantidade <> (
        select count(*) from public.trechos_de_bulas where acervo = p_acervo
    ) then
        raise exception 'Quantidade de trechos do acervo divergente';
    end if;
    insert into public.acervos_de_bulas values (p_acervo, p_quantidade)
    on conflict (versao) do update set quantidade = excluded.quantidade;
end;
$$;

create or replace function public.catalogo_do_acervo_de_bulas(p_acervo text)
returns jsonb
language sql stable
set search_path = ''
as $$
    select coalesce(jsonb_agg(distinct t.medicamento_normalizado), '[]'::jsonb)
    from public.trechos_de_bulas as t
    join public.acervos_de_bulas as a on a.versao = t.acervo
    where a.versao = p_acervo;
$$;

create or replace function public.buscar_trechos_de_bulas(
    p_acervo text, p_embedding extensions.vector, p_nomes text[],
    p_termo text, p_minimo real, p_limite integer
)
returns table (
    span_id text, medicamento_normalizado text, nome_arquivo text, id_bula text,
    texto text, pontuacao double precision
)
language sql stable
set search_path = ''
as $$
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
$$;

revoke execute on function public.publicar_acervo_de_bulas(text, integer) from public, anon, authenticated;
revoke execute on function public.catalogo_do_acervo_de_bulas(text) from public, anon, authenticated;
revoke execute on function public.buscar_trechos_de_bulas(text, extensions.vector, text[], text, real, integer)
    from public, anon, authenticated;
grant execute on function public.publicar_acervo_de_bulas(text, integer) to service_role;
grant execute on function public.catalogo_do_acervo_de_bulas(text) to service_role;
grant execute on function public.buscar_trechos_de_bulas(text, extensions.vector, text[], text, real, integer)
    to service_role;
