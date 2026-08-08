"""Single source of truth for domain entities: companies, years, roles.

All modules that need the company list, available fiscal years, or the
role→companies mapping must import from here — never hardcode elsewhere.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CompanyMeta:
    """Sector classification and required access role for a company."""

    sector: str
    role: str


COMPANIES: dict[str, CompanyMeta] = {
    "3M":       CompanyMeta(sector="Industrials",       role="industrial_analyst"),
    "CORNING":  CompanyMeta(sector="Industrials",       role="industrial_analyst"),
    "COCACOLA": CompanyMeta(sector="Consumer Staples",  role="consumer_analyst"),
    "PEPSICO":  CompanyMeta(sector="Consumer Staples",  role="consumer_analyst"),
    "VERIZON":  CompanyMeta(sector="Telecommunication", role="telecom_analyst"),
}

AVAILABLE_YEARS: list[str] = ["2021", "2022"]

# Derived: role → list of company tokens accessible to that role.
# Admin receives access to all companies.
ROLE_COMPANIES: dict[str, list[str]] = {}
for _token, _meta in COMPANIES.items():
    ROLE_COMPANIES.setdefault(_meta.role, []).append(_token)
ROLE_COMPANIES["admin"] = list(COMPANIES.keys())

# All indexed document identifiers: one entry per company × year combination.
INDEXED_DOC_NAMES: list[str] = [
    f"{company}_{year}_10K"
    for company in COMPANIES
    for year in AVAILABLE_YEARS
]
