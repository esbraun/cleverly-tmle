"""Shared labels for exact survival times."""


def time_token(time: float) -> str:
    """Preserve the fitted float in a decimal label, omitting trailing .0 on whole days."""
    return repr(float(time)).removesuffix(".0")
