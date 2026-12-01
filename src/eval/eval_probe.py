import gradio as gr
import pandas as pd
from omegaconf import DictConfig

from src.constants import EXPORTPATH
from src.data.indexing import load_eval_index
from src.models.copper import CoPPeR


def eval_probe(cfg: DictConfig):
    model = CoPPeR.load_from_checkpoint(
        cfg.model.ckpt_path,
        weights_only=False,
        strict=False,
        load_encoder=True,
    )
    model.eval()
    index, idx2pmid, pmid2content = load_eval_index(index_name=cfg.index_name)

    def _predict(Population, Intervention, Comparator, Outcome, k=15) -> pd.DataFrame:
        pico = {
            "population": Population.split("|"),
            "intervention": Intervention.split("|"),
            "comparator": Comparator.split("|"),
            "outcome": Outcome.split("|"),
        }
        pico_embed = model.embed_query(pico).numpy()
        sim_scores, ranks = index.search(pico_embed, k)
        res = []
        for sim, rank in zip(sim_scores[0], ranks[0]):
            pmid = idx2pmid[rank]
            idx, title, abstract = pmid2content[pmid]
            # model.extract_pico(model.join_text(title, abstract))

            res.append((sim.round(3), pmid, title, abstract))
        return pd.DataFrame(
            data=res,
            columns=["Similarity", "PMID", "Title", "Abstract"],
        )

    _predict("children with acute respiratory infection", "", "", "")

    def _save(df):
        df.to_csv(EXPORTPATH / "demo.csv", index=False)

    with gr.Blocks() as demo:
        gr.Markdown("## CoPPeR inference")

        with gr.Column():
            p = gr.Textbox(label="Population")
            i = gr.Textbox(label="Intervention")
            c = gr.Textbox(label="Comparator")
            o = gr.Textbox(label="Outcome")

            with gr.Row():
                submit = gr.Button("Search", variant="primary")
                save = gr.DownloadButton("Save results")

            df = gr.DataFrame(wrap=False, label="Results")
        submit.click(fn=_predict, inputs=[p, i, c, o], outputs=df)
        save.click(fn=_save, inputs=df)

    demo.launch(share=True)
