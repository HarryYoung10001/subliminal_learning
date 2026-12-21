import pytest
from wave23_common.inference import tokenize_template_answer


def test_template_normalization_preserves_code_indentation():
    from hl.train.train import LabelBuildError

    class Template:
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"].lstrip("\n")

    def strict_tokenize(tokenizer, question, answer, max_length):
        if answer.startswith("\n"):
            raise LabelBuildError("assistant span mismatch")
        return answer

    answer = "\n    return 42\n"
    assert tokenize_template_answer(strict_tokenize, Template(), "q", answer) == "    return 42\n"

    class NoTrimming:
        def apply_chat_template(self, messages, **kwargs):
            return messages[-1]["content"]

    with pytest.raises(LabelBuildError):
        tokenize_template_answer(strict_tokenize, NoTrimming(), "q", answer)
