"""Security regression tests for network-boundary validation."""

import pandas as pd
import pytest

from scraper import _cache_pack, _cache_unpack, validate_tennistonic_url


@pytest.mark.parametrize(
    "url",
    [
        "https://tennistonic.com/head-to-head-compare/A-Vs-B/",
        "https://www.tennistonic.com/stats-players/example/",
    ],
)
def test_tennistonic_allowlist_accepts_expected_hosts(url):
    assert validate_tennistonic_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://tennistonic.com/head-to-head-compare/A-Vs-B/",
        "https://tennistonic.com.evil.example/A-Vs-B/",
        "https://evil.example/?next=tennistonic.com/A-Vs-B/",
        "https://user:password@tennistonic.com/A-Vs-B/",
        "file:///etc/passwd",
        "https://127.0.0.1/A-Vs-B/",
        "https://169.254.169.254/latest/meta-data/A-Vs-B/",
        "",
    ],
)
def test_tennistonic_allowlist_rejects_untrusted_urls(url):
    with pytest.raises(ValueError):
        validate_tennistonic_url(url)


def test_scrape_cache_round_trip_uses_data_not_executable_objects():
    original = (pd.DataFrame([{"Player": "A", "Wins": 2}]), {"surface": "Hard"}, None)
    packed = _cache_pack(original)
    assert isinstance(packed, dict)
    restored = _cache_unpack(packed)
    pd.testing.assert_frame_equal(restored[0], original[0])
    assert restored[1:] == original[1:]
