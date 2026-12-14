"""
Modèle de langue unigramme estimé par maximum de vraisemblance (MLE), sans lissage.

    P(t|d)  = tf(t,d) / |d|
    P(q|d)  = produit, sur les termes t de q, de P(t|d)
    score   = log P(q|d) = somme des log P(t|d)        (évite l'underflow)

    tf(t,d) : fréquence brute du terme dans le document   (index["tf_raw"])
    |d|     : nombre de termes du document après prétraitement

Sans lissage, un seul terme de la requête absent du document donne P(q|d) = 0
(log = -inf). Ces documents ne sont pas renvoyés par rank() : ils sont "non retrouvés".
"""
import numpy as np


class MLE:
    def __init__(self, index):
        self.doc_ids = index["doc_ids"]
        self.t2i = index["t2i"]
        self.tf = index["tf_raw"]                 # documents x termes
        self.dl = self.tf.sum(axis=1)             # |d|

    def scores(self, q_tokens):
        """log P(q|d) pour chaque document (-inf si P(q|d) = 0)."""
        N = len(self.doc_ids)
        # un terme absent de toute la collection annule P(q|d) pour tous les documents
        if not q_tokens or any(t not in self.t2i for t in q_tokens):
            return np.full(N, -np.inf)

        cols = [self.t2i[t] for t in q_tokens]    # un terme répété compte plusieurs fois
        p = self.tf[:, cols] / np.maximum(self.dl, 1)[:, None]
        with np.errstate(divide="ignore"):        # log(0) = -inf, voulu
            return np.log(p).sum(axis=1)

    def rank(self, q_tokens):
        """[(doc_id, score), ...] trié décroissant, documents avec P(q|d) > 0 seulement."""
        s = self.scores(q_tokens)
        order = np.argsort(-s, kind="stable")
        return [(self.doc_ids[i], float(s[i])) for i in order if np.isfinite(s[i])]
