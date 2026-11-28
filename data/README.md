# Data

No dataset text is included here. `python code/download_data.py` downloads the raw files into this folder and checks
their SHA-256; the `code/prep_*.py` scripts then build `processed*/`.

| Dataset | Source | Licence |
|---|---|---|
| FRANK | https://github.com/artidoro/frank | MIT |
| RAGTruth (summarization) | https://github.com/ParticleMedia/RAGTruth | MIT |
| SummEval | https://huggingface.co/datasets/mteb/summeval | MIT |
| Falke et al. (2019) | https://tudatalib.ulb.tu-darmstadt.de/items/9a3612a3-4fba-400f-8b23-bf1e917d894f | CC BY-SA 4.0 |
| HelpSteer | https://huggingface.co/datasets/nvidia/HelpSteer | CC BY 4.0 |
| CNN/DM 3.0.0 (articles for Falke et al.) | https://huggingface.co/datasets/abisee/cnn_dailymail | see source |

`pair_ids/*.csv` maps each scored sentence to the `pair_id` used in `results/scores*/`. The key is
`sha1(doc_id + "\t" + sentence)[:20]`, so no text is stored.
