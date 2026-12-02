import json

import numpy as np
import pandas as pd

from src.constants import DATAPATH, QUERY_CLASSES
from src.data.indexing import build_eval_index
from src.data.load_data import load_extractions


def compute_sysrev_metrics(model):

    index = build_eval_index(model, "tmp")

    SYSREV_PATH = DATAPATH / "sysrev-seed-collection"
    with (SYSREV_PATH / "overall_collection.jsonl").open(encoding="utf-8") as f:
        sysrev_collection = [json.loads(x) for x in list(f)]

    with (SYSREV_PATH / "pico_search.json").open(encoding="utf-8") as f:
        pico_queries = json.load(f)

    df = load_extractions().select("pmid", "title", "abstract")
    pmid2content = {}
    for i, (pmid, title, abstract) in enumerate(df.iter_rows()):
        pmid2content[pmid] = (i, title, abstract)

    def _evaluate_gold(id, included_studies):
        pico = {}
        for category in QUERY_CLASSES:
            pico[category] = pico_queries[id][category].split("|")

        pico_embed = model.embed_query(pico).numpy()
        _, ranks = index.search(pico_embed, index.ntotal)

        rows = []
        for study in included_studies:
            # TODO treat dtypes cleaner
            if int(study) not in pmid2content:
                rows.append({"sysrev_id": id, "pmid": study, "rank": -1})
                continue
            rank = np.where(ranks == pmid2content[int(study)][0])[1]
            rows.append({"sysrev_id": id, "pmid": study, "rank": rank.item()})
        return rows

    rows = []
    for gold in sysrev_collection:
        rows += _evaluate_gold(gold["id"], gold["included_studies"])

    df = pd.DataFrame(rows)

    rcts = df[df["rank"] != -1]
    grouped_df: pd.DataFrame = rcts.groupby(by="sysrev_id")["rank"].agg(
        ranks=list, count="count"
    )
    grouped_df["Total Studies"] = grouped_df["count"] + (
        df[df["rank"] == -1]
        .groupby(by="sysrev_id")["rank"]
        .count()
        .reindex(grouped_df.index, fill_value=0)
    )

    def average_precision(ranks):
        """https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval), adjusted for zero based indexing."""
        AP = 0
        for i, k in enumerate(sorted(ranks)):
            AP += ((i + 1) / (k + 1)) / len(ranks)
        return AP

    grouped_df["AP"] = grouped_df["ranks"].apply(average_precision)

    grouped_df["First Hit"] = grouped_df["ranks"].apply(
        lambda ranks: np.array(ranks).min() + 1
    )
    grouped_df["RR"] = grouped_df["First Hit"].apply(lambda rank: 1 / rank)

    MAP = grouped_df["AP"].mean()
    MRR = grouped_df["RR"].mean()
    ranks = rcts["rank"].values
    return MAP, MRR, ranks
