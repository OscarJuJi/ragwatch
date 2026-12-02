"""Chunk factory shared by tests."""

from ragwatch.corpus.chunk import Chunk, approx_tokens


def make_chunk(
    chunk_id: str,
    ref: str,
    text: str,
    *,
    act: str = "AI Act",
    kind: str = "article",
    ref_tokens: tuple[str, ...] = (),
    position: int = 0,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        act=act,
        kind=kind,
        ref=ref,
        article=ref.split("(")[0],
        provisions=(ref,),
        ref_tokens=ref_tokens,
        breadcrumb=f"{act} › {ref}",
        text=text,
        n_tokens=approx_tokens(text),
        url=f"https://eur-lex.example/{chunk_id}",
        position=position,
    )
