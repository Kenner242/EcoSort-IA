import pytest

from participation import build_participation_url, make_qr_image


def test_participation_url_sets_portal_query_and_preserves_existing_query():
    url = build_participation_url(
        "https://feria.example/eco?campaign=summer&participar=0#ranking"
    )

    assert url == (
        "https://feria.example/eco?campaign=summer&participar=1#ranking"
    )


@pytest.mark.parametrize(
    "url",
    [
        "",
        "localhost:8501",
        "ftp://feria.example",
        "https://user:secret@feria.example",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "https://feria.example:99999",
    ],
)
def test_participation_url_rejects_non_public_or_invalid_addresses(url):
    with pytest.raises(ValueError):
        build_participation_url(url)


def test_qr_image_is_rgb_and_has_a_scannable_size():
    image = make_qr_image("https://feria.example/?participar=1")

    assert image.mode == "RGB"
    assert image.width == image.height
    assert image.width >= 290
