"""The hybrid model: word similarities combined with two pretrained sentence encoders, and the evaluation.

  the model    recommender.py (word similarities: TF-IDF, BM25, LSA, job family, title, seniority),
               embed.py (MiniLM and JobBERT-v2 vectors), finetune.py (MiniLM trained on our data),
               candidates.py (the 300 best jobs of each CV), fuse.py (the final score of the hybrid)
  settings     experiments.py and improve.py choose the weights on the development CVs
  evaluation   evaluate.py (the measures), report.py and compare.py (results on the test CVs),
               judge_pool.py, judge_score.py and rating_sheet.py (judged relevance)
  shared       data.py (tables, development/test split), text.py (tokens, boilerplate, seniority)
  use          recommend.py recommends jobs for one CV with the word similarities only; the full hybrid
               scores just the CVs of the evaluation

The order of the commands is in the README.
"""
