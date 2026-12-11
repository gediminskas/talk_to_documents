from talk_to_documents.llm import LLMError, strip_thinking


def test_strip_thinking_removes_closed_blocks():
    assert strip_thinking('<think>reasoning here</think>The answer.') == 'The answer.'
    assert strip_thinking('<think>a\nmultiline\nthought</think>\n\nAnswer') == 'Answer'
    assert strip_thinking('Before <think>x</think> after <think>y</think>!') == 'Before  after !'


def test_strip_thinking_leaves_plain_text_alone():
    assert strip_thinking('  just text  ') == 'just text'
    assert strip_thinking('') == ''


def test_unclosed_think_block_is_dropped():
    assert strip_thinking('Partial answer <think>still thinking and cut o') == 'Partial answer'
    assert strip_thinking('<think>only thinking') == ''


def test_llm_error_is_a_runtime_error():
    # the CLI shows RuntimeErrors as one red line instead of a traceback
    assert issubclass(LLMError, RuntimeError)


class _Msg:
    def __init__(self, content, reasoning=None):
        self.content = content
        self.reasoning_content = reasoning


class _Choice:
    def __init__(self, content, finish='stop', reasoning=None):
        self.message = _Msg(content, reasoning)
        self.finish_reason = finish


class _Client:
    def __init__(self, choice):
        self.chat = self
        self.completions = self
        self._choice = choice

    def create(self, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(choices=[self._choice], usage=None)


def _llm(choice):
    from talk_to_documents.llm import OpenAICompatibleLLM

    llm = OpenAICompatibleLLM.__new__(OpenAICompatibleLLM)
    llm.model = 'm'
    llm._client = _Client(choice)
    return llm


def test_a_normal_reply_is_returned():
    assert _llm(_Choice('hello')).complete(None, 'hi').text == 'hello'


def test_empty_reply_after_thinking_names_the_cause():
    import pytest

    from talk_to_documents.llm import LLMError

    with pytest.raises(LLMError) as info:
        _llm(_Choice('', finish='length', reasoning='let me think')).complete(None, 'hi', 500)
    message = str(info.value)
    assert 'max_tokens=500' in message and '--reasoning-budget 0' in message


def test_plain_empty_reply_is_an_error_too():
    import pytest

    from talk_to_documents.llm import LLMError

    with pytest.raises(LLMError, match='empty reply'):
        _llm(_Choice(None)).complete(None, 'hi')
