"""Find a Luxembourgish FAQ entry with an English query."""

from pathlib import Path
from tempfile import TemporaryDirectory

from letzembed import Encoder, Index

encoder = Encoder()
questions = ["Wéi vill kascht et?", "Wéini mécht de Musée op?", "Wou ass d'Gare?"]
with TemporaryDirectory() as folder:
    path = Path(folder) / "questions.index"
    Index(encoder, questions).save(path)
    index = Index.load(encoder, path)
    print(index.search("Where is the train station?", k=1))
