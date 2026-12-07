"""Static assets shared by standalone and mounted review workspaces."""
from pathlib import Path

COMMON_ASSETS = {
    '/assets/dom.js': ('dom.js', 'application/javascript'),
    '/assets/review.css': ('review.css', 'text/css'),
    '/assets/style.css': ('style.css', 'text/css'),
}
WORKSPACE_ASSETS = {
    'review': {**COMMON_ASSETS, '/assets/prompt-review.js': ('prompt-review.js', 'application/javascript')},
    'candidates': {**COMMON_ASSETS, '/assets/candidate-review.js': ('candidate-review.js', 'application/javascript')},
}


def read_asset(workspace, route):
    asset = WORKSPACE_ASSETS[workspace].get(route)
    if asset is None:
        return None
    filename, mime = asset
    return Path(__file__).with_name(filename).read_bytes(), mime
