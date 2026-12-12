"""Rebuild the paper tables, figures and PDF from the measurements:  python scripts/build_paper.py"""
import os, subprocess, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
subprocess.check_call([sys.executable, os.path.join(root, "analysis", "analyze.py")], cwd=root)
subprocess.check_call([sys.executable, os.path.join(root, "analysis", "make_tables.py")], cwd=root)
import typst
typst.compile(os.path.join(root, "paper", "main.typ"), output=os.path.join(root, "paper", "main.pdf"))
print("paper/main.pdf written")
