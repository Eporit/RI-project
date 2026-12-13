"""
Applique le modèle de langue MLE à toutes les requêtes de MED.QRY.

Entrée  : results/index.pkl        (produit par preprocessing.py)
Sortie  : results/results_MLE.pkl  ->  {"LM_MLE": {qid: [(doc_id, score), ...]}}

Lancement (depuis la racine du projet) :  python models/MLE/run_MLE.py
"""
import pickle
from pathlib import Path

from MLE import MLE

ROOT_DIR = Path(__file__).resolve().parents[2]

with open(ROOT_DIR / "results" / "index.pkl", "rb") as f:
    data = pickle.load(f)
index, q_proc, rels = data["index"], data["q_proc"], data["rels"]

model = MLE(index)
results = {"LM_MLE": {qid: model.rank(toks) for qid, toks in q_proc.items()}}

p10 = []
for qid, ranking in sorted(results["LM_MLE"].items()):
    top10 = {d for d, _ in ranking[:10]}
    p10.append(len(top10 & rels.get(qid, set())) / 10)
    absents = [t for t in q_proc[qid] if t not in index["t2i"]]
    print(f"Q{qid:2d} : {len(ranking):3d} documents retrouvés"
          + (f"  | absents de la collection : {absents}" if absents else ""))

vides = sum(not r for r in results["LM_MLE"].values())
print(f"\nRequêtes sans aucun résultat : {vides}/{len(q_proc)}")
print(f"P@10 moyenne : {sum(p10) / len(p10):.3f}")

with open(ROOT_DIR / "results" / "results_MLE.pkl", "wb") as f:
    pickle.dump(results, f)
print("Classements sauvegardés dans results/results_MLE.pkl")
