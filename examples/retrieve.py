"""Source-returning retrieval with fictional vectors and no network calls."""
from querytessera import Chunk, QueryView, QueryTesseraIndex

chunks = [Chunk("battery", "manual", "The battery lasts eight hours."),
          Chunk("screen", "manual", "The display measures six inches.")]
views = [QueryView("How long can I use it?", "manual", ("battery",))]
index = QueryTesseraIndex(chunks, [[1, 0], [0, 1]],
                         views=views, view_vectors=[[1, 0]], alpha=0.5)
hit = index.search([1, 0], k=1)[0]
assert hit.chunk is chunks[0] and hit.score == 1
print(hit.chunk.text, hit.score)
