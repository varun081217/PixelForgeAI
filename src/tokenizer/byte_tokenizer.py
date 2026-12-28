
class ByteTokenizer:

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2

    BYTE_OFFSET = 3
    VOCAB_SIZE = 259

    def __init__(self, max_length=128):
        if max_length < 2:
            raise ValueError("max_length must be at least 2")

        self.max_length = max_length

    def encode(self, text):

        if not isinstance(text, str):
            raise TypeError("Input must be a string")

        byte_values = list(text.encode("utf-8"))

        token_ids = [self.BOS_ID]

        token_ids.extend(
            byte + self.BYTE_OFFSET
            for byte in byte_values
        )

        token_ids.append(self.EOS_ID)

        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]
            token_ids[-1] = self.EOS_ID

        padding_length = self.max_length - len(token_ids)

        token_ids.extend(
            [self.PAD_ID] * padding_length
        )

        return token_ids

    def decode(self, token_ids):

        byte_values = []

        for token in token_ids:

            if token == self.EOS_ID:
                break

            if token in (self.PAD_ID, self.BOS_ID):
                continue

            if self.BYTE_OFFSET <= token < self.VOCAB_SIZE:
                byte_values.append(token - self.BYTE_OFFSET)
            else:
                raise ValueError(f"Invalid token ID: {token}")

        return bytes(byte_values).decode(
            "utf-8",
            errors="replace"
        )
