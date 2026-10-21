from rageval.retrievers import BM25, Hybrid, tokenize


class FixedRanking:
    def __init__(self, ranking: list[int]):
        self.ranking = ranking

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return [(i, 0.0) for i in self.ranking[:k]]


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Role of p53 in Cancer") == ["role", "p53", "cancer"]


def test_bm25_ranks_the_matching_document_first():
    docs = ["cats sit on mats", "dogs chase cats", "quantum entanglement of photon pairs"]
    assert BM25(docs).search("photon entanglement", 3)[0][0] == 2


def test_bm25_weights_rare_terms_above_common_ones():
    docs = ["protein folding", "protein binding", "protein kinase signaling", "kinase inhibitor"]
    # "signaling" appears once, "protein" three times, so doc 2 should beat doc 0.
    ranked = [i for i, _ in BM25(docs).search("protein signaling", 4)]
    assert ranked[0] == 2


def test_rrf_rewards_documents_ranked_well_by_both_retrievers():
    hybrid = Hybrid([FixedRanking([0, 1, 2]), FixedRanking([2, 0, 1])])
    assert [i for i, _ in hybrid.search("q", 3)] == [0, 2, 1]
