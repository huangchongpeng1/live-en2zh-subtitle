from live_subtitle.asr_engine import HallucinationFilter


def test_filter_keeps_normal_english_sentences():
    f = HallucinationFilter()
    assert f.clean("Hey everyone, welcome back to the channel.", no_speech_prob=0.1) == (
        "Hey everyone, welcome back to the channel."
    )
    assert f.clean("Let's dive right into the benchmark results.", no_speech_prob=0.2) == (
        "Let's dive right into the benchmark results."
    )


def test_filter_drops_high_no_speech_probability():
    f = HallucinationFilter(no_speech_threshold=0.65)
    assert f.clean("Thank you.", no_speech_prob=0.82) == ""


def test_filter_drops_common_whisper_silence_hallucinations():
    f = HallucinationFilter()
    for phrase in [
        "Thank you for watching.",
        "Thanks for watching!",
        "Please subscribe to my channel.",
        "Subtitles by the Amara.org community",
        "...",
        "   ",
    ]:
        assert f.clean(phrase, no_speech_prob=0.3) == ""


def test_filter_drops_runaway_word_repetition():
    f = HallucinationFilter()
    assert f.clean("the the the the the the", no_speech_prob=0.1) == ""
    assert f.clean("okay okay okay okay okay", no_speech_prob=0.1) == ""
