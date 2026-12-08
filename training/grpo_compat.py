"""Audited source hash migrations for historical Cookbook manifests."""

# These revisions differ only in the retired reward option and unused bridge
# helper. Pin both endpoints so future edits still require review.
SOURCE_HASH_MIGRATION = {
    "training/grpo.py": (
        "e1d05d5f65f1a639d31a3bfb1594b6739fd7bcc0ff0f7b2f6e4bb1c8f52e291e",
        "bbbb91fb294e819594a7f64a4e4efcd81cc6d8adf210328773050b40ae617e61",
    ),
    "training/cookbook_env.py": (
        "4936e0a495d6a642c14ec0473687baf8ae186373ff22b0f020cb477a34c38af2",
        "90d949bfe98552377e151449e62a8b414980a29c711730b95df2635341c98f84",
    ),
    "training/cookbook_dataset.py": (
        "527b7ad3d3d3e7db739c4ec0a572a9661bd8ae8782c9c6a258acdd780eb1957a",
        "29bdb47a262f9c6ce0680bbace0c87ea8b7c801c65b906827fd8ac6b6a5f80a5",
    ),
    "evaluation/harness.py": (
        "b76491bf64171c460f8d42b6b1bb6e435b9ff57359906338effc4189cad09028",
        "cb7512cbf9508a0980af8e05a5d8e7621ec0818e7ca9c33a26c9f9782c7a418f",
    ),
}


def upgrade_source_hashes(saved, current, *, recovery=False):
    """Translate audited revisions while leaving every other hash pinned."""
    upgraded = dict(saved)
    if any(current.get(path) != after for path, (_, after) in SOURCE_HASH_MIGRATION.items()):
        return upgraded
    for path, (before, after) in SOURCE_HASH_MIGRATION.items():
        if saved.get(path) == before:
            upgraded[path] = after
    if recovery or upgraded != saved:
        path = "training/grpo_compat.py"
        upgraded.setdefault(path, current[path])
    return upgraded
