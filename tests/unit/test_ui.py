from tests.support.api import make_client


def test_the_ui_page_is_served():
    client, _ = make_client()
    with client:
        response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert 'id="ask-form"' in html and "Not legal advice" in html
    assert "/v1/ask" in html and "/v1/feedback" in html
    assert '<option value="omniroute">OmniRoute</option>' in html
    assert "innerHTML" not in html  # model output is rendered as text nodes only
