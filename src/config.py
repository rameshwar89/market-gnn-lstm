"""Shared project configuration for the tracked stock universe."""

COMPANIES = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "ITC.NS",
    "LT.NS",
    "HINDUNILVR.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
    "BAJFINANCE.NS",
    "MARUTI.NS",
    "WIPRO.NS",
]

COMPANY_KEYWORDS = {
    "RELIANCE.NS": {"reliance", "reliance industries", "jio", "mukesh ambani", "reliance retail"},
    "TCS.NS": {"tcs", "tata consultancy", "tata consultancy services", "tata consulting"},
    "HDFCBANK.NS": {"hdfc bank", "hdfc", "hdfcbank"},
    "INFY.NS": {"infosys", "infy", "narayana murthy"},
    "ICICIBANK.NS": {"icici bank", "icici", "icicibank"},
    "SBIN.NS": {"state bank of india", "sbi", "sbin"},
    "BHARTIARTL.NS": {"bharti airtel", "airtel"},
    "ITC.NS": {"itc", "itc limited"},
    "LT.NS": {"larsen toubro", "larsen & toubro", "l&t"},
    "HINDUNILVR.NS": {"hindustan unilever", "hul", "hindunilvr"},
    "KOTAKBANK.NS": {"kotak mahindra bank", "kotak bank", "kotak", "kotakbank"},
    "AXISBANK.NS": {"axis bank", "axisbank"},
    "BAJFINANCE.NS": {"bajaj finance", "bajfinance"},
    "MARUTI.NS": {"maruti suzuki", "maruti", "maruti suzuki india"},
    "WIPRO.NS": {"wipro"},
}

COMPANY_SECTORS = {
    "RELIANCE.NS": "energy_telecom_retail",
    "TCS.NS": "it_services",
    "HDFCBANK.NS": "banking",
    "INFY.NS": "it_services",
    "ICICIBANK.NS": "banking",
    "SBIN.NS": "banking",
    "BHARTIARTL.NS": "telecom",
    "ITC.NS": "fmcg_hotels_tobacco",
    "LT.NS": "capital_goods_infra",
    "HINDUNILVR.NS": "fmcg",
    "KOTAKBANK.NS": "banking",
    "AXISBANK.NS": "banking",
    "BAJFINANCE.NS": "nbfc_finance",
    "MARUTI.NS": "auto",
    "WIPRO.NS": "it_services",
}

SECTOR_KEYWORDS = {
    "banking": {
        "bank", "banks", "banking", "lender", "lenders", "credit growth",
        "deposit", "deposits", "loan growth", "npa", "bad loans", "rbi",
        "repo rate", "monetary policy",
    },
    "nbfc_finance": {
        "nbfc", "non banking finance", "consumer finance", "personal loan",
        "credit growth", "rbi", "repo rate", "lending", "loan growth",
    },
    "it_services": {
        "it services", "software services", "outsourcing", "technology services",
        "generative ai", "ai spending", "us clients", "deal wins", "h-1b",
        "visa", "rupee", "dollar", "nasdaq", "tech spending",
    },
    "telecom": {
        "telecom", "tariff hike", "5g", "spectrum", "subscriber", "arpu",
        "mobile services", "telecom regulator", "trai",
    },
    "energy_telecom_retail": {
        "crude oil", "oil prices", "refining margin", "gross refining margin",
        "petrochemical", "natural gas", "retail", "telecom", "jio", "tariff hike",
    },
    "fmcg": {
        "fmcg", "consumer goods", "rural demand", "urban demand", "monsoon",
        "palm oil", "input cost", "inflation", "consumer spending",
    },
    "fmcg_hotels_tobacco": {
        "fmcg", "cigarette", "tobacco", "gst", "hotels", "paperboard",
        "rural demand", "consumer spending", "monsoon",
    },
    "capital_goods_infra": {
        "infrastructure", "capital goods", "order inflow", "capex",
        "engineering", "construction", "defence order", "metro rail",
        "road projects", "power transmission",
    },
    "auto": {
        "auto", "automobile", "passenger vehicle", "car sales", "suv",
        "electric vehicle", "ev", "hybrid", "chip shortage", "steel prices",
        "vehicle exports",
    },
}

INDIA_CONTEXT_KEYWORDS = {
    "india", "indian", "nse", "bse", "sensex", "nifty", "rupee", "rbi",
    "sebi", "government", "centre", "union budget", "gst", "monsoon",
    "lok sabha", "new delhi", "mumbai",
}

MACRO_KEYWORDS = {
    "tariff", "tariffs", "trade war", "import duty", "export duty",
    "us tariffs", "trump", "rbi policy", "repo rate", "inflation",
    "crude oil", "rupee", "fii", "foreign investors", "budget", "gst",
}

TRUSTED_NEWS_DOMAINS = {
    "economictimes.indiatimes.com",
    "m.economictimes.com",
    "thehindubusinessline.com",
    "www.thehindubusinessline.com",
    "thehindu.com",
    "www.thehindu.com",
    "moneycontrol.com",
    "www.moneycontrol.com",
    "business-standard.com",
    "www.business-standard.com",
    "livemint.com",
    "www.livemint.com",
    "financialexpress.com",
    "www.financialexpress.com",
    "cnbctv18.com",
    "www.cnbctv18.com",
    "ndtvprofit.com",
    "www.ndtvprofit.com",
    "reuters.com",
    "www.reuters.com",
}

COMPANY_NEWS_QUERIES = {
    ticker: (
        "("
        + " OR ".join(
            f'"{keyword}"' if " " in keyword or "&" in keyword else keyword
            for keyword in sorted(keywords)
        )
        + ") AND (stock OR shares OR earnings OR revenue OR profit OR market)"
    )
    for ticker, keywords in COMPANY_KEYWORDS.items()
}

COMPANY_COLORS = {
    "RELIANCE.NS": "#E4572E",
    "TCS.NS": "#4C78A8",
    "HDFCBANK.NS": "#2E8B57",
    "INFY.NS": "#58508D",
    "ICICIBANK.NS": "#F28E2B",
    "SBIN.NS": "#1F77B4",
    "BHARTIARTL.NS": "#D62728",
    "ITC.NS": "#59A14F",
    "LT.NS": "#6B6ECF",
    "HINDUNILVR.NS": "#17BECF",
    "KOTAKBANK.NS": "#B07AA1",
    "AXISBANK.NS": "#A0CBE8",
    "BAJFINANCE.NS": "#FFBE7D",
    "MARUTI.NS": "#8CD17D",
    "WIPRO.NS": "#9C755F",
}
