from live_subtitle.stabilizer import TextStabilizer


def test_stabilizer_grows_monotonically_without_rewriting_confirmed_prefix():
    st = TextStabilizer()

    # Pass 1 (interim): holds back unstable last word
    out1 = st.update(1, "Here is the reason", is_final=False)
    assert out1 == "Here is the"

    # Pass 2 (interim): earlier words locked, new confirmed words append smoothly
    out2 = st.update(1, "Here is the reason for my", is_final=False)
    assert out2.startswith("Here is the")
    assert out2 == "Here is the reason for"

    # Pass 3 (interim jitter): Whisper tries to alter an earlier word ("Here's") -> locked prefix stays stable!
    out3 = st.update(1, "Here's the reason for my question today", is_final=False)
    assert out3.startswith("Here is the reason for")

    # Final: releases complete trailing words cleanly
    out4 = st.update(1, "Here is the reason for my question.", is_final=True)
    assert out4 == "Here is the reason for my question."


def test_stabilizer_strips_repeated_words_across_utterance_boundary():
    st = TextStabilizer()

    f1 = st.update(1, "at some point inside the company.", is_final=True)
    assert f1 == "at some point inside the company."

    # Next utterance accidentally repeats "inside the company" at start
    f2 = st.update(2, "inside the company here is my question.", is_final=True)
    assert f2 == "here is my question."


def test_stabilizer_handles_short_single_word_final():
    st = TextStabilizer()
    assert st.update(1, "Exactly.", is_final=False) == ""
    assert st.update(1, "Exactly.", is_final=True) == "Exactly."
