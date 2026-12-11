"""Источники отчёта и их оформление по ГОСТам.

Данные проверены 08.12.2026 (набор wikimedia/wikipedia – 11.12.2026) по первичным записям: Crossref (DOI, страницы трудов ACL и журнала), PMLR и JMLR (страницы),
proceedings.neurips.cc (том, страницы, DOI), OpenReview (ICLR, COLM), arXiv (авторы, препринты). Все адреса открывались.

Три формы записи:
  listing(k)  – запись в «Списке использованных источников»: ГОСТ Р 7.0.100-2018 (области через «. — »,
                заголовок – первый автор при 1–3 авторах, при 4 – без заголовка, при 5 и более – первые три [et al.], п. 5.2.6.8;
                «Текст : электронный» / «Текст : непосредственный», DOI перед ним, п. 7.2.1.7; URL и дата обращения в конце).
  first(k)    – первичная подстрочная ссылка: ГОСТ Р 7.0.5-2008 (разд. 6) и ГОСТ Р 7.0.108-2022 (разд. 5): «. — » заменены точкой
                (7.0.5 п. 4.9.1, 7.0.108 п. 5.1), до трёх авторов в заголовке, вид содержания не приводится (7.0.108 п. 5.3.7).
  repeat(k)   – повторная ссылка, не следующая сразу за первичной: заголовок и основное заглавие (7.0.5 п. 8.4);
                при четырёх и более авторах – только основное заглавие. Ссылка сразу после такой же – «Ibid.» (7.0.5 п. 8.10).
"""

ACCESS = "08.12.2026"          # дата обращения к сетевым документам
ARXIV = "arXiv"
NB = "\u00a0"                    # неразрывный пробел: инициалы и фамилия, «P. 12», «Vol. 3» не разрываются

# authors: (фамилия, инициалы) в порядке источника; team – коллективный автор перед именами
S = {
    "multypo": dict(au=[("Zhao", "R."), ("Liu", "Y."), ("Altinger", "L."), ("Schütze", "H."), ("Hedderich", "M. A.")],
                    t="Evaluating Robustness of Large Language Models Against Multilingual Typographical Errors",
                    short="Evaluating Robustness of Large Language Models…",
                    host="Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
                    year=2026, pages="16059–16078", doi="10.18653/v1/2026.acl-long.729", url="https://aclanthology.org/2026.acl-long.729/"),
    "ghosh": dict(au=[("Ghosh", "P."), ("Jyothi", "P.")],
                  t="Language Models are not Equally Robust to Non-Canonical Tokenization across Languages",
                  short="Language Models are not Equally Robust…",
                  host=ARXIV, year=2026, url="https://arxiv.org/abs/2607.26831"),
    "kaplan": dict(au=[("Kaplan", "G."), ("Oren", "M."), ("Reif", "Y."), ("Schwartz", "R.")],
                   t="From Tokens to Words", sub="On the Inner Lexicon of LLMs",
                   host="The Thirteenth International Conference on Learning Representations (ICLR 2025)", year=2025,
                   url="https://openreview.net/forum?id=328vch6tRs"),
    "busigin": dict(au=[("Busigin", "B."), ("Pinter", "Y.")], t="Inside the LLM Word Factory",
                    host="Findings of the Association for Computational Linguistics: EMNLP 2026", year=2026, pages="35230–35249",
                    doi="10.18653/2026.findings-emnlp.1654", url="https://aclanthology.org/2026.findings-emnlp.1654/"),
    "mehta": dict(au=[("Mehta", "M."), ("Subramani", "N."), ("Xu", "Z."), ("Gupta", "A."), ("Srikumar", "V.")],
                  t="Defragmenting Language Models", sub="An Interpretability-based Approach for Vocabulary Expansion",
                  host="Conference on Language Modeling (COLM 2026)", year=2026, url="https://openreview.net/forum?id=L51eBqvjLb"),
    "harrasse": dict(au=[("Harrasse", "A."), ("Draye", "F."), ("Pandey", "P. S."), ("Jin", "Z."), ("Schölkopf", "B.")],
                     t="Tracing Multilingual Representations in LLMs with Cross-Layer Transcoders",
                     short="Tracing Multilingual Representations in LLMs…", host=ARXIV, year=2025, url="https://arxiv.org/abs/2511.10840"),
    "petrov": dict(au=[("Petrov", "A."), ("La Malfa", "E."), ("Torr", "P. H. S."), ("Bibi", "A.")],
                   t="Language Model Tokenizers Introduce Unfairness Between Languages",
                   short="Language Model Tokenizers Introduce Unfairness…",
                   host="Advances in Neural Information Processing Systems", year=2023, vol="Vol. 36", pages="36963–36990",
                   doi="10.52202/075280-1608",
                   url="https://proceedings.neurips.cc/paper_files/paper/2023/hash/74bb24dca8334adce292883b4b651eda-Abstract-Conference.html"),
    "rust": dict(au=[("Rust", "P."), ("Pfeiffer", "J."), ("Vulić", "I."), ("Ruder", "S."), ("Gurevych", "I.")],
                 t="How Good is Your Tokenizer?", sub="On the Monolingual Performance of Multilingual Language Models",
                 host="Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International "
                      "Joint Conference on Natural Language Processing (Volume 1: Long Papers)",
                 year=2021, pages="3118–3135", doi="10.18653/v1/2021.acl-long.243", url="https://aclanthology.org/2021.acl-long.243/"),
    "tikh23": dict(au=[("Tikhomirov", "M."), ("Chernyshev", "D.")], t="Impact of Tokenization on LLaMa Russian Adaptation",
                   host=ARXIV, year=2023, url="https://arxiv.org/abs/2312.02598"),
    "tikh24": dict(au=[("Tikhomirov", "M."), ("Chernyshov", "D.")],     # так в журнальной версии (в препринте – Chernyshev)
                   t="Facilitating Large Language Model Russian Adaptation with Learned Embedding Propagation",
                   short="Facilitating Large Language Model Russian Adaptation…",
                   host="Journal of Language and Education", year=2024, vol="Vol. 10, No. 4", pages="130–145",
                   doi="10.17323/jle.2024.22224", url="https://doi.org/10.17323/jle.2024.22224"),
    "patchscopes": dict(au=[("Ghandeharioun", "A."), ("Caciularu", "A."), ("Pearce", "A."), ("Dixon", "L."), ("Geva", "M.")],
                        t="Patchscopes", sub="A Unifying Framework for Inspecting Hidden Representations of Language Models",
                        host="Proceedings of the 41st International Conference on Machine Learning", year=2024,
                        series="Proceedings of Machine Learning Research ; vol. 235", pages="15466–15490",
                        url="https://proceedings.mlr.press/v235/ghandeharioun24a.html"),
    "meng": dict(au=[("Meng", "K."), ("Bau", "D."), ("Andonian", "A."), ("Belinkov", "Y.")],
                 t="Locating and Editing Factual Associations in GPT",
                 host="Advances in Neural Information Processing Systems", year=2022, vol="Vol. 35", pages="17359–17372",
                 doi="10.52202/068431-1262",
                 url="https://proceedings.neurips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html"),
    "zhang": dict(au=[("Zhang", "F."), ("Nanda", "N.")],
                  t="Towards Best Practices of Activation Patching in Language Models", sub="Metrics and Methods",
                  host="The Twelfth International Conference on Learning Representations (ICLR 2024)", year=2024,
                  url="https://openreview.net/forum?id=Hf17y6u9BC"),
    "ethayarajh": dict(au=[("Ethayarajh", "K.")],
                       t="How Contextual are Contextualized Word Representations?", sub="Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings",
                       host="Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International "
                            "Joint Conference on Natural Language Processing (EMNLP-IJCNLP)",
                       year=2019, pages="55–65", doi="10.18653/v1/D19-1006", url="https://aclanthology.org/D19-1006/"),
    "timkey": dict(au=[("Timkey", "W."), ("van Schijndel", "M.")],
                   t="All Bark and No Bite", sub="Rogue Dimensions in Transformer Language Models Obscure Representational Quality",
                   host="Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing", year=2021, pages="4527–4546",
                   doi="10.18653/v1/2021.emnlp-main.372", url="https://aclanthology.org/2021.emnlp-main.372/"),
    "kornblith": dict(au=[("Kornblith", "S."), ("Norouzi", "M."), ("Lee", "H."), ("Hinton", "G.")],
                      t="Similarity of Neural Network Representations Revisited",
                      host="Proceedings of the 36th International Conference on Machine Learning", year=2019,
                      series="Proceedings of Machine Learning Research ; vol. 97", pages="3519–3529",
                      url="https://proceedings.mlr.press/v97/kornblith19a.html"),
    "song": dict(au=[("Song", "L."), ("Smola", "A."), ("Gretton", "A."), ("Bedo", "J."), ("Borgwardt", "K.")],
                 t="Feature Selection via Dependence Maximization",
                 host="Journal of Machine Learning Research", year=2012, vol="Vol. 13", pages="1393–1434",
                 url="https://jmlr.org/papers/v13/song12a.html"),
    "davari": dict(au=[("Davari", "M."), ("Horoi", "S."), ("Natik", "A."), ("Lajoie", "G."), ("Wolf", "G."), ("Belilovsky", "E.")],
                   t="Reliability of CKA as a Similarity Measure in Deep Learning",
                   host="The Eleventh International Conference on Learning Representations (ICLR 2023)", year=2023,
                   url="https://openreview.net/forum?id=8HRvyxc606"),
    "qwen": dict(team="Qwen Team", au=[("Yang", "A."), ("Yang", "B."), ("Zhang", "B."), ("Hui", "B.")],
                 t="Qwen2.5 Technical Report", host=ARXIV, year=2024, url="https://arxiv.org/abs/2412.15115"),
    "flores": dict(team="NLLB Team", au=[("Costa-jussà", "M. R."), ("Cross", "J."), ("Çelebi", "O."), ("Elbayad", "M.")],
                   t="No Language Left Behind", sub="Scaling Human-Centered Machine Translation",
                   host=ARXIV, year=2022, url="https://arxiv.org/abs/2207.04672"),
    "belebele": dict(au=[("Bandarkar", "L."), ("Liang", "D."), ("Muller", "B."), ("Artetxe", "M."), ("Shukla", "S. N.")],
                     t="The Belebele Benchmark", sub="a Parallel Reading Comprehension Dataset in 122 Language Variants",
                     host="Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
                     year=2024, pages="749–775", doi="10.18653/v1/2024.acl-long.44", url="https://aclanthology.org/2024.acl-long.44/"),
    # набор данных без авторов: описание под заглавием, ответственность – организация (ГОСТ Р 7.0.100-2018, п. 5.2.6.1)
    "ruwiki": dict(au=[], org="Wikimedia Foundation", t="Wikimedia Wikipedia", sub="[набор данных], подмножество 20231101.ru",
                   short="Wikimedia Wikipedia", host="Hugging Face", year=2023, url="https://huggingface.co/datasets/wikimedia/wikipedia",
                   access="11.12.2026"),
    "sage": dict(au=[("Martynov", "N."), ("Baushenko", "M."), ("Kozlova", "A."), ("Kolomeytseva", "K."), ("Abramov", "A.")],
                 t="A Methodology for Generative Spelling Correction via Natural Spelling Errors Emulation across Multiple Domains and Languages",
                 short="A Methodology for Generative Spelling Correction…",
                 host="Findings of the Association for Computational Linguistics: EACL 2024", year=2024, pages="138–155",
                 doi="10.18653/v1/2024.findings-eacl.10", url="https://aclanthology.org/2024.findings-eacl.10/"),
    "jfleg": dict(au=[("Napoles", "C."), ("Sakaguchi", "K."), ("Tetreault", "J.")],
                  t="JFLEG", sub="A Fluency Corpus and Benchmark for Grammatical Error Correction",
                  host="Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: "
                       "Volume 2, Short Papers", year=2017, pages="229–234", doi="10.18653/v1/E17-2037", url="https://aclanthology.org/E17-2037/"),
    "efron": dict(au=[("Efron", "B."), ("Tibshirani", "R. J.")], t="An Introduction to the Bootstrap",
                  book="New York : Chapman & Hall, 1993", extent="436 p."),
    "lora": dict(au=[("Hu", "E. J."), ("Shen", "Y."), ("Wallis", "P."), ("Allen-Zhu", "Z."), ("Li", "Y.")],
                 t="LoRA", sub="Low-Rank Adaptation of Large Language Models",
                 host="The Tenth International Conference on Learning Representations (ICLR 2022)", year=2022,
                 url="https://openreview.net/forum?id=nZeVKeeFYf9"),
    "kudo": dict(au=[("Kudo", "T.")],
                 t="Subword Regularization", sub="Improving Neural Network Translation Models with Multiple Subword Candidates",
                 host="Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
                 year=2018, pages="66–75", doi="10.18653/v1/P18-1007", url="https://aclanthology.org/P18-1007/"),
    "bpedrop": dict(au=[("Provilkov", "I."), ("Emelianenko", "D."), ("Voita", "E.")],
                    t="BPE-Dropout", sub="Simple and Effective Subword Regularization",
                    host="Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics", year=2020, pages="1882–1892",
                    doi="10.18653/v1/2020.acl-main.170", url="https://aclanthology.org/2020.acl-main.170/"),
}
# у статей с пятью и более авторами в источнике указано больше имён, чем хранится здесь (нужны только первые три)
N_AUTHORS = {"multypo": 5, "mehta": 5, "harrasse": 5, "rust": 5, "patchscopes": 5, "song": 5, "davari": 6, "qwen": 44, "flores": 39,
             "belebele": 10, "sage": 6, "lora": 8}


def _n(k):
    return N_AUTHORS.get(k, len(S[k]["au"]))


def _title(s):
    """основное заглавие и сведения, относящиеся к заглавию, через предписанный знак « : »"""
    return s["t"] + (" : " + s["sub"] if s.get("sub") else "")


def _resp(k):
    """сведения об ответственности: до четырёх имён полностью, при пяти и более – первые три и [et al.] (7.0.100 п. 5.2.6.8)"""
    s = S[k]
    if not s["au"]:
        return s.get("org", "")
    names = [f"{i.replace(' ', NB)}{NB}{f}" for f, i in s["au"]]
    names = names[:3] if _n(k) >= 5 else names[:4]
    if s.get("team"):
        names = [s["team"]] + names[:2]
    return ", ".join(names) + (" [et al.]" if _n(k) >= 5 else "")


def _head(k, upto):
    """заголовок записи: фамилия, инициалы – одного автора (список) или до трёх авторов (подстрочная ссылка)"""
    return ", ".join(f"{f},{NB}{i.replace(' ', NB)}" for f, i in S[k]["au"][:upto])


def _end(x):
    return x if x.endswith((".", "?", "!", "…")) else x + "."


def listing(k):
    """ГОСТ Р 7.0.100-2018"""
    s = S[k]; n = _n(k)
    if "book" in s:
        return f"{_head(k, 1)} {_title(s)} / {_resp(k)}. — {s['book']}. — {s['extent'].replace(' ', NB)} — Текст : непосредственный."
    if n == 0:
        lead = _title(s) + (f" / {_resp(k)}" if _resp(k) else "")
    elif n <= 3:
        lead = f"{_head(k, 1)} {_title(s)}" + ("" if n == 1 else f" / {_resp(k)}")
    else:
        lead = f"{_title(s)} / {_resp(k)}"
    parts = [_end(lead)]
    if s.get("doi"):
        parts.append(f"DOI {s['doi']}.")
    host = [s["host"], str(s["year"])] + ([s["vol"].replace(" ", NB)] if s.get("vol") else []) + ([f"({s['series']})"] if s.get("series") else []) \
        + ([f"P.{NB}{s['pages']}"] if s.get("pages") else [])
    parts.append("Текст : электронный // " + ". — ".join(host) + ".")
    parts.append(f"URL: {s['url']} (дата обращения: {s.get('access', ACCESS)}).")
    return " — ".join(parts)


def first(k):
    """первичная подстрочная ссылка: ГОСТ Р 7.0.5-2008, разд. 6; ГОСТ Р 7.0.108-2022, разд. 5"""
    s = S[k]; n = _n(k)
    if "book" in s:
        return f"{_head(k, 3)} {_title(s)}. {s['book']}. {s['extent'].replace(' ', NB)}"
    lead = f"{_head(k, 3)} {_title(s)}" if 1 <= n <= 3 else f"{_title(s)}" + (f" / {_resp(k)}" if _resp(k) else "")
    host = [s["host"], str(s["year"])] + ([s["vol"].replace(" ", NB)] if s.get("vol") else []) + ([f"({s['series']})"] if s.get("series") else []) \
        + ([f"P.{NB}{s['pages']}"] if s.get("pages") else [])
    return f"{lead} // " + ". ".join(host) + f". URL: {s['url']} (дата обращения: {s.get('access', ACCESS)})."


def repeat(k):
    """повторная ссылка: ГОСТ Р 7.0.5-2008, п. 8.4"""
    s = S[k]; t = s.get("short", s["t"])
    return _end(f"{_head(k, 3)} {t}" if 1 <= _n(k) <= 3 else t)


if __name__ == "__main__":
    for k in S:
        print(k); print("  список:", listing(k)); print("  сноска:", first(k)); print("  повтор:", repeat(k))
