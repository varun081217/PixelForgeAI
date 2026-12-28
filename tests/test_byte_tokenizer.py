
import pytest
from src.tokenizer.byte_tokenizer import ByteTokenizer


def test_normal_text():
    tokenizer = ByteTokenizer()
    text = "Hello world"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_unicode():
    tokenizer = ByteTokenizer()
    text = "Café 🚀"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_empty_text():
    tokenizer = ByteTokenizer()
    assert tokenizer.decode(tokenizer.encode("")) == ""


def test_truncation():
    tokenizer = ByteTokenizer(max_length=6)
    assert tokenizer.decode(tokenizer.encode("abcdefgh")) == "abcd"


def test_invalid_input():
    tokenizer = ByteTokenizer()
    with pytest.raises(TypeError):
        tokenizer.encode(123)


def test_invalid_token():
    tokenizer = ByteTokenizer()
    with pytest.raises(ValueError):
        tokenizer.decode([999])


def test_vocabulary():
    tokenizer = ByteTokenizer()
    assert tokenizer.VOCAB_SIZE == 259
