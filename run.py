from cage.ideation_engine import IdeationConfig, LLMBackend, run_ideation

cfg = IdeationConfig(
    backend=LLMBackend.OLLAMA,
    ollama_model="llama3.2",

    # Termos a EXCLUIR — seções irrelevantes dos PDFs
    keywords_exclude=[
        "acknowledgements", "acknowledgments",
        "references", "bibliography",
        "doi:", "issn", "isbn",
        "funded by", "conflict of interest", "Lavandeira", "LAVANDERIA", "Jeans"
    ],

    # Termos a PRIORIZAR — seu domínio de pesquisa
    keywords_boost=[
        "efluente", "têxtil", "jeans", "corante",
        "DBO", "DQO", "licenciamento", "CPRH",
        "resíduo industrial", "qualidade da água",
    ],
)

hipotese = run_ideation(cfg)
print(hipotese.model_dump_json(indent=2))
