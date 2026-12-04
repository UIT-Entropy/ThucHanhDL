from .seq2seq import Seq2Seq


class Seq2seqLSTM(Seq2Seq):
    def __init__(self, vocab, hidden_size=256):
        super().__init__(vocab, "bahdanau", hidden_size)
