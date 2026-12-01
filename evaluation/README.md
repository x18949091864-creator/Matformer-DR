# Evaluation entrypoints

MP Bulk uses scripts/test_bulk.sh and its frozen portable worker. JARVIS FE, OPT and MP FE use matformer_public.evaluate with an authenticated checkpoint recipe and explicit external data paths. Its CPU --check verifies files and strictly loads model states without held-out inference. The authorized GPU action writes new evidence. Historical scripts for each task also remain in src/ and the scope matrix distinguishes them.

Offline statistical replay is separate from Test. See analysis/paired.py and analysis/reproduce_review.py.
