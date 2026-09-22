from tokencheck.domain import Message
from tokencheck.generation.echo import EchoGenerator
from tokencheck.verification.tokens import capture_fixture, verify_token_fixtures


def test_golden_fixture_verifies_consumed_token_ids() -> None:
    generator = EchoGenerator()
    fixture = capture_fixture(
        "unicode",
        (Message(role="system", content="Be brief."), Message(role="user", content="café 🚀")),
        generator,
        "reviewer",
    )
    report = verify_token_fixtures(generator, (fixture,))
    assert report.passed
    assert report.fixtures[0].failures == ()


def test_token_id_drift_fails_verification() -> None:
    generator = EchoGenerator()
    fixture = capture_fixture(
        "plain", (Message(role="user", content="hello"),), generator, "reviewer"
    ).model_copy(update={"expected_token_ids_hash": "0" * 64})
    report = verify_token_fixtures(generator, (fixture,))
    assert not report.passed
    assert "input token IDs changed" in report.fixtures[0].failures


def test_fixture_records_human_reviewer() -> None:
    fixture = capture_fixture(
        "fixture", (Message(role="user", content="hello"),), EchoGenerator(), "owner"
    )
    assert fixture.reviewed_by == "owner"
