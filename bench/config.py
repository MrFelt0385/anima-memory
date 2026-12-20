"""Configuration partagée des bancs ANIMA.

TOP_K : nombre de lignes datées servies au lecteur (budget de récupération).
Décidé le 2026-12-19 : K12 par défaut (28/60 = 46,7 % au juge officiel LongMemEval,
contre 25/60 = 41,7 % pour le top-6 ; +4 questions de temporel, +2 de multi-session).
Reproduire l'ancien comportement : ANIMA_TOP_K=6 python3 ...
"""
import os

TOP_K = int(os.environ.get("ANIMA_TOP_K", "12"))
