"""Free-text anonymisation (survey/questions.md: remove names, IDs, contact details)."""

from roommate import schema as S
from roommate.clean import clean, redact_pii
from roommate.fake import make_fake
from roommate.load import encode, load_responses


def test_redact_pii_removes_names_emails_and_phone_numbers():
    text = ("My name is John Chan, email john.chan@example.com, "
            "phone +852 9123 4567, student ID 56789012.")
    out = redact_pii(text)
    for leak in ("John", "john.chan", "9123", "56789012", "example.com"):
        assert leak not in out
    for placeholder in ("[name]", "[email]", "[phone]"):
        assert placeholder in out


def test_redact_pii_removes_links_and_social_handles():
    out = redact_pii("Instagram @alex_chan, portfolio https://example.com/me")
    assert "alex_chan" not in out
    assert "example.com" not in out
    assert "[handle]" in out and "[link]" in out


def test_redact_pii_leaves_ordinary_sentences_alone():
    text = "I am fairly relaxed about tidiness and usually sleep early."
    assert redact_pii(text) == text
    assert redact_pii("") == ""
    assert redact_pii(None) is None


def test_redact_pii_keeps_a_name_but_drops_the_rest():
    out = redact_pii("I am John and I am tidy.")
    assert "John" not in out
    assert "tidy" in out


def test_clean_redacts_free_text_before_scoring(tmp_path):
    df = make_fake(40, seed=5)
    df[S.TEXT] = "My name is John Chan, email john@example.com, phone 91234567."
    path = tmp_path / "fake.csv"
    df.to_csv(path, index=False)

    cohort, log = clean(encode(load_responses(path)))
    joined = " ".join(cohort["text"])
    assert len(cohort) > 0
    for leak in ("John Chan", "john@example.com", "91234567"):
        assert leak not in joined
    assert "[email]" in joined
    assert any(name == "Free text anonymised" for name, _, _ in log)
