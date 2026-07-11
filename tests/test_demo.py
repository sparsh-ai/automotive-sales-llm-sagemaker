from html.parser import HTMLParser
from pathlib import Path


class LandmarkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.h1_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        self.tags.append(tag)
        if tag == "h1":
            self.h1_count += 1


def test_demo_has_accessible_landmarks_and_honest_evidence_status() -> None:
    root = Path(__file__).parents[1]
    html = (root / "demo" / "index.html").read_text()
    parser = LandmarkParser()
    parser.feed(html)

    assert "main" in parser.tags
    assert "nav" in parser.tags
    assert parser.h1_count == 1
    assert "Live AWS evaluation complete" in html
    assert "Release gate blocked" in html
    assert "300 scored" in html
    assert "production-ready" not in html.lower()
    assert "client commissioned" not in html.lower()
