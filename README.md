
#  **Semiconductor Research Assistant**

**A RAG-powered AI tool for semiconductor industry research and technical analysis.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-FF4B4B)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![Groq](https://img.shields.io/badge/LLM-Groq_gpt--oss--20b-black)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-306AFF)
![HuggingFace](https://img.shields.io/badge/Embeddings-HuggingFace-yellow)


##  **Overview**

The **Semiconductor Research Assistant** is an advanced **RAG-based (Retrieval-Augmented Generation)** application designed for **semiconductor industry research**, combining the speed of **Groq_gpt--oss--20b**, the flexibility of **LangChain**, and the efficiency of **ChromaDB**.

Upload PDFs, provide URLs, or load technical sources — then ask **high-level engineering, market, or fabrication-related questions** and get **precise, cited answers** instantly.

---


##  Features

- **Multi-Source Processing**: Upload PDFs or provide URLs (arXiv, news articles, technical papers)
- **Intelligent Q&A**: Ask technical questions and get cited answers from your documents
- **Session-Based**: Each user gets isolated, private storage
- **Export Functionality**: Download Q&A sessions as Markdown


---

## [Live App](https://semiconductor-research-assistant-rag.streamlit.app/)

<img width="1680" height="925" alt="image" src="https://github.com/user-attachments/assets/a0eec016-050e-4d30-bffe-1b2d2650b77d" />



----

* ##  Tech Stack

- **Framework**: Streamlit
- **LLM**: Groq (openai/gpt-oss-20b)
- **Vector DB**: ChromaDB (in-memory)
- **Embeddings**: HuggingFace Sentence Transformers
- **Orchestration**: LangChain

---

##  Quick Start

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Add your Groq API key to `.env`
4. Run: `streamlit run main.py`
---


##  Architecture

```mermaid
flowchart LR
    subgraph UI["Streamlit Application"]
        A["PDF uploads"]
        B["URL inputs"]
        C["Question & retrieval settings"]
        D["Answer, sources & export"]
    end

    subgraph ING["Ingestion Pipeline"]
        E["URL validation\nHTTP/HTTPS, private-IP & localhost checks"]
        F["PDF loader\nPyPDFLoader"]
        G["Web loader\nUnstructuredURLLoader"]
        H["Fallback HTML extractor\nBeautifulSoup"]
        I["Recursive chunking\n1000 chars / 150 overlap"]
    end

    subgraph RAG["Session RAG Core"]
        J["HuggingFace embeddings"]
        K[("ChromaDB\nin-memory vector store")]
        L["Similarity retriever\nTop-k chunks"]
        M["Prompt template\ngrounded semiconductor analyst"]
        N["Groq LLM\nLlama/GPT-compatible model"]
    end

    subgraph STATE["Ephemeral Session State"]
        O["Processed & failed sources"]
        P["Vector store & LLM instances"]
    end

    subgraph EVAL["Offline Evaluation"]
        Q["Golden dataset\n41 questions"]
        R["Retrieval & answer metrics"]
    end

    A --> F
    B --> E
    E -->|"PDF"| F
    E -->|"HTML"| G
    G -->|"Primary extraction succeeds"| I
    G -->|"Insufficient/failed"| H
    H --> I
    F --> I
    I --> J --> K

    C --> L
    K --> L
    L --> M --> N --> D
    L -. "Retrieved source metadata" .-> D

    K --- P
    O --- P
    Q -. "Uses process_inputs\nand generate_answer" .-> ING
    Q -. "Uses process_inputs\nand generate_answer" .-> RAG
    RAG -. "Generated answers & chunks" .-> R
```

---
## Evaluation

I evaluated the app on a golden set of **41 questions over 11 public HBM papers**:
35 answerable questions, each with a reference answer, key facts and a verified
evidence quote and page number, plus 6 trap questions the papers can't answer.
`eval/run_eval.py` runs the app's own `process_inputs` and `generate_answer`,
then scores every answer. The judge model (gpt-oss-120b) differs from the app's
model (gpt-oss-20b), so the app doesn't grade itself.

**Baseline (k = 5)**

| Metric | Score | Method |
|---|---|---|
| Context recall (page / strict) | 0.67 / 0.44 | Cited page, or exact evidence quote, in the top-5 chunks |
| Context precision (page / strict) | 0.49 / 0.35 | Rank-weighted share of relevant retrieved chunks |
| Faithfulness | 0.83 | LLM judge checks each answer claim against the retrieved chunks |
| Answer relevancy | 0.76 | Judge generates questions from the answer; embedding similarity to the original |
| Answer correctness | 0.60 | Key facts present in the answer |
| Trap questions refused | 6 / 6 | Declined every unanswerable question |

**What it showed:** the model stays grounded (it refused every trap and rarely
added unsupported claims), but retrieval is the bottleneck: the right page reached the model only two-thirds of the time. Next steps are a k sweep, smaller chunks and hybrid keyword + vector search, each measured
against this baseline.


##  Use Cases

- Competitive analysis (compare TSMC vs Intel approaches)
- Technical research (EUV lithography, GAA transistors)
- Market intelligence (industry trends, financial reports)
- Academic research (IEEE papers, arXiv preprints)


---


##  Privacy

- Session-isolated storage
- No data persistence between sessions
- No data shared between users

##  Future Enhancements

- [ ] Multi-turn conversations with memory
- [ ] Advanced RAG techniques (re-ranking, query expansion)
- [ ] Support for more document types (DOCX, HTML)
- [ ] Retrieval improvements: k sweep, smaller chunks, hybrid search
---



Contact

Ashita C

[LinkedIn Profile](https://www.linkedin.com/in/ashita-chandnani/)









