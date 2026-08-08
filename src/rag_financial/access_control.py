"""Access control model — role → companies mapping.

Roles are checked at retrieval time (pre-filter in VectorStore), so no
unauthorized content ever reaches the LLM.
"""

from .domain import ROLE_COMPANIES


def allowed_companies(role: str) -> list[str]:
    """Return the list of company tokens accessible to a given role.

    Args:
        role: User role string (e.g. 'tech_analyst', 'admin').

    Returns:
        List of company tokens. Empty list if role is unknown.
    """
    return ROLE_COMPANIES.get(role, [])


def valid_roles() -> list[str]:
    """Return all defined roles."""
    return list(ROLE_COMPANIES.keys())
