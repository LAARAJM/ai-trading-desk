"""Univers d'investissement : ~100 grandes capitalisations US + ETF, avec secteur et groupes de risque."""
from __future__ import annotations

STOCKS: dict[str, str] = {
    # Technologie
    "AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech", "AVGO": "Tech", "ORCL": "Tech", "CRM": "Tech",
    "ADBE": "Tech", "AMD": "Tech", "CSCO": "Tech", "ACN": "Tech", "IBM": "Tech", "INTU": "Tech",
    "QCOM": "Tech", "TXN": "Tech", "AMAT": "Tech", "MU": "Tech", "INTC": "Tech", "PLTR": "Tech", "NOW": "Tech",
    # Communication
    "GOOGL": "Comm", "META": "Comm", "NFLX": "Comm", "DIS": "Comm", "CMCSA": "Comm", "T": "Comm",
    "VZ": "Comm", "TMUS": "Comm", "CHTR": "Comm",
    # Consommation discrétionnaire
    "AMZN": "ConsDisc", "TSLA": "ConsDisc", "HD": "ConsDisc", "MCD": "ConsDisc", "NKE": "ConsDisc",
    "LOW": "ConsDisc", "SBUX": "ConsDisc", "BKNG": "ConsDisc", "GM": "ConsDisc",
    # Consommation de base
    "WMT": "Staples", "PG": "Staples", "KO": "Staples", "PEP": "Staples", "COST": "Staples",
    "MDLZ": "Staples", "MO": "Staples", "PM": "Staples", "CL": "Staples",
    # Santé
    "LLY": "Health", "UNH": "Health", "JNJ": "Health", "ABBV": "Health", "MRK": "Health", "PFE": "Health",
    "TMO": "Health", "ABT": "Health", "DHR": "Health", "AMGN": "Health", "GILD": "Health", "BMY": "Health",
    "CVS": "Health", "MDT": "Health", "ISRG": "Health",
    # Finance
    "JPM": "Fin", "BAC": "Fin", "WFC": "Fin", "GS": "Fin", "MS": "Fin", "C": "Fin", "BLK": "Fin",
    "SCHW": "Fin", "AXP": "Fin", "V": "Fin", "MA": "Fin", "BRK.B": "Fin", "COF": "Fin", "USB": "Fin",
    "PYPL": "Fin", "MET": "Fin", "AIG": "Fin", "SPGI": "Fin",
    # Industrie
    "CAT": "Indus", "DE": "Indus", "BA": "Indus", "GE": "Indus", "HON": "Indus", "UNP": "Indus",
    "UPS": "Indus", "LMT": "Indus", "RTX": "Indus", "MMM": "Indus", "GD": "Indus", "FDX": "Indus", "EMR": "Indus",
    # Énergie, services publics, immobilier, matériaux
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    "NEE": "Util", "DUK": "Util", "SO": "Util",
    "AMT": "RealEst", "SPG": "RealEst",
    "LIN": "Mater", "DOW": "Mater",
}

# ETF sectoriels : tradables et utilisés pour la force relative / rotation sectorielle.
SECTOR_ETF: dict[str, str] = {
    "Tech": "XLK", "Comm": "XLC", "ConsDisc": "XLY", "Staples": "XLP", "Health": "XLV", "Fin": "XLF",
    "Indus": "XLI", "Energy": "XLE", "Util": "XLU", "RealEst": "XLRE", "Mater": "XLB",
}

# ETF indices tradables. Répartition sectorielle approximative (« look-through ») pour les plafonds.
INDEX_ETF_LOOKTHROUGH: dict[str, dict[str, float]] = {
    "SPY": {"Tech": 0.33, "Fin": 0.13, "Health": 0.10, "ConsDisc": 0.10, "Comm": 0.09, "Indus": 0.08,
            "Staples": 0.06, "Energy": 0.03, "Util": 0.03, "RealEst": 0.02, "Mater": 0.02},
    "QQQ": {"Tech": 0.55, "Comm": 0.16, "ConsDisc": 0.14, "Staples": 0.05, "Health": 0.06, "Indus": 0.04},
}

# Thermomètres macro (non tradés) : petites capi, obligations longues, or, dollar, pétrole,
# volatilité, crédit high-yield et investment-grade, S&P équipondéré (largeur du marché).
MACRO_TAPE = ["SPY", "QQQ", "IWM", "TLT", "GLD", "UUP", "USO", "VIXY", "HYG", "LQD", "RSP"]

# Groupes de risque corrélés (plafonds dédiés).
CLUSTERS: dict[str, dict] = {
    "semis": {"members": {"NVDA": 1, "AMD": 1, "AVGO": 1, "QCOM": 1, "TXN": 1, "AMAT": 1, "MU": 1, "INTC": 1},
              "cap": 0.15},
    "megacap_tech": {"members": {"AAPL": 1, "MSFT": 1, "GOOGL": 1, "META": 1, "AMZN": 1, "NVDA": 1, "QQQ": 0.5},
                     "cap": 0.40},
}


def tradable_universe() -> list[str]:
    return sorted(set(STOCKS) | set(SECTOR_ETF.values()) | set(INDEX_ETF_LOOKTHROUGH))


def is_etf(sym: str) -> bool:
    return sym in INDEX_ETF_LOOKTHROUGH or sym in SECTOR_ETF.values()


def sector_weights(sym: str) -> dict[str, float]:
    """Exposition sectorielle d'1 $ investi dans sym."""
    if sym in STOCKS:
        return {STOCKS[sym]: 1.0}
    if sym in INDEX_ETF_LOOKTHROUGH:
        return INDEX_ETF_LOOKTHROUGH[sym]
    for sector, etf in SECTOR_ETF.items():
        if etf == sym:
            return {sector: 1.0}
    return {}


def sector_of(sym: str) -> str:
    if sym in STOCKS:
        return STOCKS[sym]
    for sector, etf in SECTOR_ETF.items():
        if etf == sym:
            return sector
    return "Index"
