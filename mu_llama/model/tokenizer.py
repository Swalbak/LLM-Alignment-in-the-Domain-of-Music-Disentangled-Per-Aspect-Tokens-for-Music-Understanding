"""
LLaMA SentencePiece 토크나이저 래퍼.
LLaMA-2 배포본의 tokenizer.model 파일을 사용한다.
"""

from sentencepiece import SentencePieceProcessor


class Tokenizer:
    def __init__(self, model_path: str):
        self.sp = SentencePieceProcessor(model_file=model_path)
        self.n_words = self.sp.vocab_size()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()
        self.pad_id = self.sp.pad_id()

    def encode(self, s: str, bos: bool, eos: bool):
        t = self.sp.encode(s)
        if bos:
            t = [self.bos_id] + t
        if eos:
            t = t + [self.eos_id]
        return t

    def decode(self, t):
        return self.sp.decode(t)
