"""Display-only relative labels; never resolve these strings as filesystem paths."""


def safe_relative_label(label):
    return (
        isinstance(label, str)
        and 0 < len(label) <= 180
        and label == label.strip()
        and not any(ord(c) < 32 or ord(c) == 127 or c in "\\:" for c in label)
        and all(part not in ("", ".", "..") for part in label.split("/"))
    )
